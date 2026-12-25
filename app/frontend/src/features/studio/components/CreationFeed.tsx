import {
  ArrowUpRight,
  Clock3,
  Heart,
  Layers,
  LoaderCircle,
  MessagesSquare,
  Sparkles,
  Wand2,
} from "lucide-react";
import { memo, useCallback, useEffect, useMemo, useRef, useState } from "react";

import { ImageDetailDrawer } from "../../../components/ImageDetailDrawer";
import { Tooltip } from "../../../components/Tooltip";
import type { NotificationInput } from "../../../hooks/useNotifications";
import { type MessageKey, useI18n } from "../../../i18n";
import { api, errorMessage } from "../../../lib/api";
import { fileName, formatDuration, formatRelativeTime } from "../../../lib/format";
import {
  generationRemixFromMetadata,
  type GenerationRemix,
} from "../../../lib/generation";
import {
  GRID_THUMBNAIL_SIDES,
  thumbnailSrcSet,
  thumbnailUrl,
} from "../../../lib/images";
import type { ImageRecord, Job, ServiceStatus } from "../../../types/api";
import type { GalleryUpdate } from "../../../views/GalleryView";

const FEED_LIMIT = 24;
const FEED_SIZES = "(max-width: 560px) 48vw, (max-width: 1100px) 32vw, 240px";

const PROMPT_STARTERS: MessageKey[] = [
  "Editorial portrait in soft window light, 85mm film grain",
  "Minimalist concrete pavilion at dusk, warm interior glow",
  "Macro glass perfume bottle on dark volcanic stone, studio rim light",
];

function isOwnedBackgroundJob(job: Job): boolean {
  const subdir = job.request.output?.subdir ?? job.effective?.output.subdir ?? "";
  return /^(comparisons|workflows|edits)\/[0-9a-f]{32}(?:\/|$)/.test(subdir);
}

interface CreationFeedProps {
  enabled: boolean;
  acceptedJobs: Job[];
  status: ServiceStatus | null;
  galleryUpdate?: GalleryUpdate;
  onOpenQueue?: () => void;
  onOpenGallery?: (outputPath?: string) => void;
  onRemix?: (remix: GenerationRemix) => void;
  onOpenChatEdit?: (imageId: string) => void;
  onSendToWorkflow?: (imageIds: string[]) => void;
  onEmptyChange?: (empty: boolean) => void;
  onPickStarter?: (prompt: string) => void;
  onNotify: (input: NotificationInput) => void;
}

export const CreationFeed = memo(function CreationFeed({
  enabled,
  acceptedJobs,
  status,
  galleryUpdate,
  onOpenQueue,
  onOpenGallery,
  onRemix,
  onOpenChatEdit,
  onSendToWorkflow,
  onEmptyChange,
  onPickStarter,
  onNotify,
}: CreationFeedProps) {
  const { locale, t } = useI18n();
  const [images, setImages] = useState<ImageRecord[]>([]);
  const [loading, setLoading] = useState(false);
  const [savedOnly, setSavedOnly] = useState(false);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [favoritePendingIds, setFavoritePendingIds] = useState<ReadonlySet<string>>(
    () => new Set(),
  );
  const [remixPendingId, setRemixPendingId] = useState<string | null>(null);
  const controllerRef = useRef<AbortController | null>(null);
  const mountedRef = useRef(true);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      controllerRef.current?.abort();
    };
  }, []);

  const loadFeed = useCallback(
    async (silent = false) => {
      if (!enabled) return;
      controllerRef.current?.abort();
      const controller = new AbortController();
      controllerRef.current = controller;
      if (!silent) {
        setLoading(true);
      }
      try {
        const response = await api.images(FEED_LIMIT, null, controller.signal, {
          origin: "job",
          ...(savedOnly ? { favorite: true } : {}),
        });
        if (!mountedRef.current || controller.signal.aborted) return;
        setImages(response.images);
      } catch {
        // The Studio composer remains usable even if the feed cannot load.
      } finally {
        if (mountedRef.current && !controller.signal.aborted) {
          setLoading(false);
        }
      }
    },
    [enabled, savedOnly],
  );

  useEffect(() => {
    if (!enabled) return;
    void loadFeed(false);
  }, [enabled, loadFeed]);

  // Refresh silently whenever the live stream reports new or deleted images.
  const updateToken = galleryUpdate?.token ?? 0;
  useEffect(() => {
    if (!enabled || updateToken === 0) return;
    if (galleryUpdate?.deletedIds.length) {
      const deleted = new Set(galleryUpdate.deletedIds);
      setImages((current) => current.filter((img) => !deleted.has(img.id)));
      setSelectedId((current) => (current && deleted.has(current) ? null : current));
    }
    void loadFeed(true);
  }, [enabled, updateToken, galleryUpdate?.deletedIds, loadFeed]);

  const activeJobs = useMemo(
    () =>
      acceptedJobs
        .filter(
          (job) =>
            (job.state === "running" || job.state === "queued") &&
            !isOwnedBackgroundJob(job),
        )
        .sort((a, b) => {
          if (a.state !== b.state) return a.state === "running" ? -1 : 1;
          return (b.created_at ?? "").localeCompare(a.created_at ?? "");
        }),
    [acceptedJobs],
  );

  const selectedIndex = selectedId
    ? images.findIndex((item) => item.id === selectedId)
    : -1;
  const selectedImage = selectedIndex >= 0 ? images[selectedIndex] : null;

  const handleToggleFavorite = useCallback(
    async (image: ImageRecord) => {
      if (favoritePendingIds.has(image.id)) return;
      const next = image.favorite !== true;
      setFavoritePendingIds((current) => new Set(current).add(image.id));
      try {
        await api.setFavorite(image.id, next);
        if (!mountedRef.current) return;
        setImages((current) => {
          if (savedOnly && !next) {
            return current.filter((item) => item.id !== image.id);
          }
          return current.map((item) =>
            item.id === image.id ? { ...item, favorite: next } : item,
          );
        });
      } catch (error) {
        onNotify({
          tone: "error",
          title: next ? t("Could not save the image") : t("Could not unsave it"),
          description: errorMessage(error, locale),
        });
      } finally {
        if (mountedRef.current) {
          setFavoritePendingIds((current) => {
            const copy = new Set(current);
            copy.delete(image.id);
            return copy;
          });
        }
      }
    },
    [favoritePendingIds, locale, onNotify, savedOnly, t],
  );

  const handleQuickRemix = useCallback(
    async (image: ImageRecord) => {
      if (!onRemix || remixPendingId === image.id) return;
      setRemixPendingId(image.id);
      try {
        const data = await api.generationData(image.id);
        if (!mountedRef.current) return;
        const remix = generationRemixFromMetadata(data, image.path);
        if (remix) {
          onRemix(remix);
        } else {
          onNotify({
            tone: "info",
            title: t("No embedded generation data"),
          });
        }
      } catch (error) {
        onNotify({
          tone: "error",
          title: t("Could not open image"),
          description: errorMessage(error, locale),
        });
      } finally {
        if (mountedRef.current) {
          setRemixPendingId((current) => (current === image.id ? null : current));
        }
      }
    },
    [locale, onNotify, onRemix, remixPendingId, t],
  );

  const handleDeleted = useCallback((deleted: ImageRecord) => {
    setImages((current) => current.filter((item) => item.id !== deleted.id));
    setSelectedId((current) => (current === deleted.id ? null : current));
  }, []);

  const hasContent = activeJobs.length > 0 || images.length > 0;
  const isHeroEmpty = enabled && !loading && !hasContent && !savedOnly;

  useEffect(() => {
    onEmptyChange?.(isHeroEmpty);
  }, [isHeroEmpty, onEmptyChange]);

  if (!enabled) {
    return null;
  }

  return (
    <section className="creation-feed" aria-label={t("Recent creations")}>
      <div className="creation-feed__bar">
        <div className="creation-feed__filters" role="group" aria-label={t("Recent creations")}>
          <button
            type="button"
            className={`creation-feed__pill ${!savedOnly ? "is-active" : ""}`}
            aria-pressed={!savedOnly}
            onClick={() => setSavedOnly(false)}
          >
            {t("Recent")}
          </button>
          <button
            type="button"
            className={`creation-feed__pill ${savedOnly ? "is-active" : ""}`}
            aria-pressed={savedOnly}
            onClick={() => setSavedOnly(true)}
          >
            <Heart size={13} aria-hidden="true" />
            {t("Saved")}
          </button>
        </div>

        <div className="creation-feed__bar-right">
          {activeJobs.length > 0 && (
            <button
              type="button"
              className="creation-feed__active-chip"
              onClick={onOpenQueue}
            >
              <LoaderCircle size={13} className="spin" aria-hidden="true" />
              <span>
                {t("{count} active jobs", { count: activeJobs.length })}
              </span>
            </button>
          )}
          {onOpenGallery && (
            <button
              type="button"
              className="creation-feed__gallery-link"
              onClick={() => onOpenGallery()}
            >
              <span>{t("Open gallery")}</span>
              <ArrowUpRight size={14} aria-hidden="true" />
            </button>
          )}
        </div>
      </div>

      {loading && !hasContent ? (
        <div className="creation-feed__grid" aria-busy="true">
          {Array.from({ length: 8 }, (_, index) => (
            <div key={index} className="creation-feed__skeleton" />
          ))}
        </div>
      ) : !hasContent ? (
        <div className="creation-feed__empty">
          <div className="creation-feed__empty-icon" aria-hidden="true">
            <Sparkles size={22} />
          </div>
          <h2>{t(savedOnly ? "Nothing saved yet" : "Start creating")}</h2>
          <p>
            {t(
              savedOnly
                ? "Use the heart on a tile to keep the frames worth returning to."
                : "Type a prompt below to generate your first image. New renders appear here live.",
            )}
          </p>
          {!savedOnly && onPickStarter && (
            <div className="creation-feed__starters" aria-label={t("Try an idea")}>
              {PROMPT_STARTERS.map((starter) => {
                const text = t(starter);
                return (
                  <button
                    key={starter}
                    type="button"
                    className="creation-feed__starter"
                    onClick={() => onPickStarter(text)}
                  >
                    <Sparkles size={13} aria-hidden="true" />
                    <span>{text}</span>
                  </button>
                );
              })}
            </div>
          )}
        </div>
      ) : (
        <div className="creation-feed__grid" role="list">
          {activeJobs.map((job) => {
            const running = job.state === "running";
            const stage = running && status?.state === "running" ? status.stage : null;
            const eta =
              running &&
              status?.state === "running" &&
              status.current?.source === "submitted" &&
              status.eta_seconds != null
                ? formatDuration(status.eta_seconds, locale)
                : null;
            const width = job.effective?.params.width ?? job.request.params?.width;
            const height = job.effective?.params.height ?? job.request.params?.height;
            return (
              <article
                key={job.id}
                className={`creation-feed__live-card ${running ? "is-running" : "is-queued"}`}
                role="listitem"
              >
                <button
                  type="button"
                  className="creation-feed__live-button"
                  onClick={onOpenQueue}
                >
                  <div className="creation-feed__live-badge">
                    {running ? (
                      <LoaderCircle size={14} className="spin" aria-hidden="true" />
                    ) : (
                      <Clock3 size={14} aria-hidden="true" />
                    )}
                    <span>{running ? t("Generating") : t("Queued")}</span>
                  </div>
                  <div className="creation-feed__live-body">
                    <p className="creation-feed__live-prompt">
                      {job.request.prompt?.trim() || t("Generating")}
                    </p>
                    <span className="creation-feed__live-meta">
                      {stage ? (
                        <>
                          <span>{stage}</span>
                          {eta && <span>· {eta}</span>}
                        </>
                      ) : width && height ? (
                        <span>
                          {width} × {height}
                        </span>
                      ) : null}
                    </span>
                  </div>
                  <span className="creation-feed__live-bar" aria-hidden="true" />
                </button>
              </article>
            );
          })}

          {images.map((image, index) => {
            const favorite = image.favorite === true;
            const favBusy = favoritePendingIds.has(image.id);
            const remixBusy = remixPendingId === image.id;
            return (
              <article
                key={image.id}
                className="creation-feed__card"
                role="listitem"
              >
                <button
                  type="button"
                  className="creation-feed__media-button"
                  onClick={() => setSelectedId(image.id)}
                  aria-label={t("View details for {path}", { path: image.path })}
                >
                  <img
                    src={thumbnailUrl(image, GRID_THUMBNAIL_SIDES[1])}
                    srcSet={thumbnailSrcSet(image)}
                    sizes={FEED_SIZES}
                    alt={fileName(image.path)}
                    loading={index < 8 ? "eager" : "lazy"}
                    decoding="async"
                    draggable={false}
                  />
                  <span className="creation-feed__dims">
                    {image.width} × {image.height}
                  </span>
                </button>

                <button
                  type="button"
                  className={`creation-feed__fav ${favorite ? "is-on" : ""}`}
                  onClick={() => void handleToggleFavorite(image)}
                  disabled={favBusy}
                  aria-pressed={favorite}
                  aria-label={t(favorite ? "Unsave {path}" : "Save {path}", {
                    path: image.path,
                  })}
                >
                  <Heart size={14} aria-hidden="true" />
                </button>

                <div className="creation-feed__overlay">
                  <span className="creation-feed__time">
                    {formatRelativeTime(image.modified_at, locale)}
                  </span>
                  <div className="creation-feed__actions">
                    {onRemix && (
                      <Tooltip label={t("Remix")} placement="top">
                        <button
                          type="button"
                          className="creation-feed__action"
                          onClick={() => void handleQuickRemix(image)}
                          disabled={remixBusy}
                          aria-label={t("Remix")}
                        >
                          {remixBusy ? (
                            <LoaderCircle size={13} className="spin" aria-hidden="true" />
                          ) : (
                            <Wand2 size={13} aria-hidden="true" />
                          )}
                          <span>{t("Remix")}</span>
                        </button>
                      </Tooltip>
                    )}
                    {onOpenChatEdit && (
                      <Tooltip label={t("Chat edit")} placement="top">
                        <button
                          type="button"
                          className="creation-feed__action creation-feed__action--icon"
                          onClick={() => onOpenChatEdit(image.id)}
                          aria-label={t("Chat edit")}
                        >
                          <MessagesSquare size={13} aria-hidden="true" />
                        </button>
                      </Tooltip>
                    )}
                    {onSendToWorkflow && (
                      <Tooltip label={t("Workflows")} placement="top">
                        <button
                          type="button"
                          className="creation-feed__action creation-feed__action--icon"
                          onClick={() => onSendToWorkflow([image.id])}
                          aria-label={t("Workflows")}
                        >
                          <Layers size={13} aria-hidden="true" />
                        </button>
                      </Tooltip>
                    )}
                  </div>
                </div>
              </article>
            );
          })}
        </div>
      )}

      {selectedImage && (
        <ImageDetailDrawer
          image={selectedImage}
          items={images}
          onSelectImage={(item) => setSelectedId(item.id)}
          onClose={() => setSelectedId(null)}
          onDeleted={handleDeleted}
          onToggleFavorite={(img) => void handleToggleFavorite(img)}
          favoritePending={favoritePendingIds.has(selectedImage.id)}
          onRemix={
            onRemix
              ? (remix) => {
                  setSelectedId(null);
                  onRemix(remix);
                }
              : undefined
          }
          onOpenChatEdit={
            onOpenChatEdit
              ? (imageId) => {
                  setSelectedId(null);
                  onOpenChatEdit(imageId);
                }
              : undefined
          }
          onSendToWorkflow={
            onSendToWorkflow
              ? (imageIds) => {
                  setSelectedId(null);
                  onSendToWorkflow(imageIds);
                }
              : undefined
          }
          onNotify={onNotify}
          onPrevious={
            selectedIndex > 0
              ? () => setSelectedId(images[selectedIndex - 1].id)
              : null
          }
          onNext={
            selectedIndex >= 0 && selectedIndex < images.length - 1
              ? () => setSelectedId(images[selectedIndex + 1].id)
              : null
          }
          position={selectedIndex + 1}
          total={images.length}
        />
      )}
    </section>
  );
});
