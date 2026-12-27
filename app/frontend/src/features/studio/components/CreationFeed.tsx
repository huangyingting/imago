import {
  ArrowUpRight,
  Clock3,
  Heart,
  Layers,
  LoaderCircle,
  MessagesSquare,
  Wand2,
} from "lucide-react";
import { memo, useCallback, useEffect, useMemo, useRef, useState } from "react";

import { ImageDetailDrawer } from "../../../components/LazyImageDetailDrawer";
import { Badge, Chip, EmptyState, IconButton } from "../../../components/ui";
import type { NotificationInput } from "../../../hooks/useNotifications";
import { useI18n } from "../../../i18n";
import { api, errorMessage } from "../../../lib/api";
import { fileName, formatDuration } from "../../../lib/format";
import {
  generationRemixFromMetadata,
  type GenerationRemix,
} from "../../../lib/generation";
import {
  GRID_THUMBNAIL_SIDES,
  thumbnailSrcSet,
  thumbnailUrl,
} from "../../../lib/images";
import { fetchGenerationData } from "../../../lib/queries";
import type { ImageRecord, Job } from "../../../types/api";
import type { GalleryUpdate } from "../../../types/workspace";
import type { StudioStatus } from "../domain/studioStatus";

const FEED_LIMIT = 24;
const FEED_SIZES = "112px";

function isOwnedBackgroundJob(job: Job): boolean {
  const subdir = job.request.output?.subdir ?? job.effective?.output.subdir ?? "";
  return /^(comparisons|workflows|edits)\/[0-9a-f]{32}(?:\/|$)/.test(subdir);
}

interface CreationFeedProps {
  acceptedJobs: Job[];
  status: StudioStatus | null;
  galleryUpdate?: GalleryUpdate;
  onOpenQueue?: () => void;
  onOpenGallery?: (outputPath?: string) => void;
  onRemix?: (remix: GenerationRemix) => void;
  onOpenChatEdit?: (imageId: string) => void;
  onSendToWorkflow?: (imageIds: string[]) => void;
  onEmptyChange?: (empty: boolean) => void;
  onNotify: (input: NotificationInput) => void;
}

export const CreationFeed = memo(function CreationFeed({
  acceptedJobs,
  status,
  galleryUpdate,
  onOpenQueue,
  onOpenGallery,
  onRemix,
  onOpenChatEdit,
  onSendToWorkflow,
  onEmptyChange,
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
      controllerRef.current?.abort();
      const controller = new AbortController();
      controllerRef.current = controller;
      if (!silent) {
        setLoading(true);
      }
      try {
        const response = await api.images(FEED_LIMIT, null, controller.signal, {
          origin: "create",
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
    [savedOnly],
  );

  useEffect(() => {
    void loadFeed(false);
  }, [loadFeed]);

  // Refresh silently whenever the live stream reports new or deleted images.
  const updateToken = galleryUpdate?.token ?? 0;
  useEffect(() => {
    if (updateToken === 0) return;
    if (galleryUpdate?.deletedIds.length) {
      const deleted = new Set(galleryUpdate.deletedIds);
      setImages((current) => current.filter((img) => !deleted.has(img.id)));
      setSelectedId((current) => (current && deleted.has(current) ? null : current));
    }
    void loadFeed(true);
  }, [updateToken, galleryUpdate?.deletedIds, loadFeed]);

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
        const data = await fetchGenerationData(
          image.urls.generation_data,
          `${image.id}:${image.revision}`,
          { passSignal: false },
        );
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
  // Hide the bottom filmstrip completely while empty (including initial fetch)
  // so fresh workspaces stay 100% focused on the prompt + right inspector.
  const isFeedEmpty = !hasContent && !savedOnly;

  useEffect(() => {
    onEmptyChange?.(isFeedEmpty);
  }, [isFeedEmpty, onEmptyChange]);

  return (
    <section className="creation-feed" aria-label={t("Recent creations")}>
      <div className="creation-feed__bar static pt-0 px-0 pb-1.5 bg-transparent flex items-center justify-between gap-2">
        <div className="inline-flex items-center gap-[3px] p-0.5 bg-surface border border-line rounded-full" role="group" aria-label={t("Recent creations")}>
          <Chip
            size="sm"
            active={!savedOnly}
            className="creation-feed__pill"
            aria-pressed={!savedOnly}
            onClick={() => setSavedOnly(false)}
          >
            {t("Recent")}
          </Chip>
          <Chip
            size="sm"
            active={savedOnly}
            className="creation-feed__pill"
            aria-pressed={savedOnly}
            icon={<Heart size={12} aria-hidden="true" />}
            onClick={() => setSavedOnly(true)}
          >
            {t("Saved")}
          </Chip>
        </div>

        <div className="inline-flex items-center gap-1.5">
          {activeJobs.length > 0 && (
            <Chip
              size="sm"
              className="creation-feed__active-chip font-semibold hover:bg-accent-soft hover:border-accent-line hover:-translate-y-px"
              icon={<LoaderCircle size={12} className="spin" aria-hidden="true" />}
              onClick={onOpenQueue}
            >
              <span>
                {t("{count} active jobs", { count: activeJobs.length })}
              </span>
            </Chip>
          )}
          {onOpenGallery && (
            <Chip
              size="sm"
              variant="ghost"
              className="creation-feed__gallery-link group"
              onClick={() => onOpenGallery()}
            >
              <span>{t("Open gallery")}</span>
              <ArrowUpRight
                size={13}
                className="transition-transform duration-(--dur-fast) ease-(--ease-spring) group-hover:translate-x-[1.5px] group-hover:-translate-y-[1.5px]"
                aria-hidden="true"
              />
            </Chip>
          )}
        </div>
      </div>

      {loading && !hasContent ? (
        <div className="creation-feed__strip flex overscroll-x-contain [scrollbar-width:thin] snap-x snap-proximity overflow-x-auto overflow-y-hidden items-stretch gap-2 pt-0.5 px-px pb-1 scroll-none" aria-busy="true">
          {Array.from({ length: 6 }, (_, index) => (
            <div key={index} className="creation-feed__skeleton flex-none rounded-sm border border-line" />
          ))}
        </div>
      ) : !hasContent ? (
        savedOnly ? (
          <EmptyState as="div" inline className="creation-feed__empty min-h-24">
            <strong className="text-ink font-semibold">{t("Nothing saved yet")}</strong>
            <span>
              {t("Use the heart on a tile to keep the frames worth returning to.")}
            </span>
          </EmptyState>
        ) : null
      ) : (
        <div className="creation-feed__strip flex overscroll-x-contain [scrollbar-width:thin] snap-x snap-proximity overflow-x-auto overflow-y-hidden items-stretch gap-2 pt-0.5 px-px pb-1 scroll-none" role="list">
          {activeJobs.map((job) => {
            const running = job.state === "running";
            const stage = running && status?.state === "running" ? status.stage : null;
            const eta =
              running &&
              status?.state === "running" &&
              status.source === "submitted" &&
              status.etaSeconds !== null
                ? formatDuration(status.etaSeconds, locale)
                : null;
            const width = job.effective?.params.width ?? job.request.params?.width;
            const height = job.effective?.params.height ?? job.request.params?.height;
            return (
              <article
                key={job.id}
                className={`creation-feed__live-card snap-start flex-none rounded-sm overflow-hidden border border-accent-line shadow-md ${running ? "is-running" : "is-queued"}`}
                role="listitem"
              >
                <button
                  type="button"
                  className="size-full relative z-1 flex flex-col justify-between pt-2 px-[9px] pb-2.5 bg-transparent border-0 text-ink text-left cursor-pointer"
                  onClick={onOpenQueue}
                >
                  <Badge tone="accent" className="w-fit border border-accent-line backdrop-blur-[10px]">
                    {running ? (
                      <LoaderCircle size={12} className="spin" aria-hidden="true" />
                    ) : (
                      <Clock3 size={12} aria-hidden="true" />
                    )}
                    <span>{running ? t("Generating") : t("Queued")}</span>
                  </Badge>
                  <div className="grid gap-[3px] mt-auto">
                    <p className="line-clamp-2 overflow-hidden text-2xs font-medium leading-[1.3] text-ink">
                      {job.request.prompt?.trim() || t("Generating")}
                    </p>
                    <span className="inline-flex items-center gap-1 text-muted font-mono text-2xs">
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
                  <span className="creation-feed__live-bar absolute inset-x-0 bottom-0 bg-surface-3 h-[3px] overflow-hidden" aria-hidden="true" />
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
                className="creation-feed__card snap-start hover:-translate-y-px relative flex-none rounded-sm overflow-hidden bg-surface border border-line shadow-md hover:border-accent-line hover:shadow-lg"
                role="listitem"
              >
                <button
                  type="button"
                  className="creation-feed__media-button size-full relative block p-0 bg-media border-0 cursor-pointer overflow-hidden"
                  onClick={() => setSelectedId(image.id)}
                  aria-label={t("View details for {path}", { path: image.path })}
                >
                  <img
                    className="media-cover"
                    src={thumbnailUrl(image, GRID_THUMBNAIL_SIDES[0])}
                    srcSet={thumbnailSrcSet(image)}
                    sizes={FEED_SIZES}
                    alt={fileName(image.path)}
                    loading={index < 10 ? "eager" : "lazy"}
                    decoding="async"
                    draggable={false}
                  />
                </button>

                <IconButton
                  variant="media"
                  size="sm"
                  tooltip={false}
                  className={`media-btn--fav creation-feed__fav top-[5px] right-[5px] size-6 absolute z-2 ${favorite ? "is-on" : ""}`.trim()}
                  onClick={() => void handleToggleFavorite(image)}
                  disabled={favBusy}
                  aria-pressed={favorite}
                  label={t(favorite ? "Unsave {path}" : "Save {path}", {
                    path: image.path,
                  })}
                >
                  <Heart size={12} aria-hidden="true" />
                </IconButton>

                <div className="media-card__overlay creation-feed__overlay absolute z-2 flex items-center justify-center pt-4.5 px-[5px] pb-[5px] text-media-ink max-tablet:justify-center">
                  <div className="inline-flex items-center gap-1 flex-none">
                    {onRemix && (
                      <IconButton
                        variant="media"
                        size="sm"
                        tooltipPlacement="top"
                        className="size-6"
                        onClick={() => void handleQuickRemix(image)}
                        disabled={remixBusy}
                        label={t("Remix")}
                      >
                        {remixBusy ? (
                          <LoaderCircle size={12} className="spin" aria-hidden="true" />
                        ) : (
                          <Wand2 size={12} aria-hidden="true" />
                        )}
                      </IconButton>
                    )}
                    {onOpenChatEdit && (
                      <IconButton
                        variant="media"
                        size="sm"
                        tooltipPlacement="top"
                        className="size-6"
                        onClick={() => onOpenChatEdit(image.id)}
                        label={t("Chat edit")}
                      >
                        <MessagesSquare size={12} aria-hidden="true" />
                      </IconButton>
                    )}
                    {onSendToWorkflow && (
                      <IconButton
                        variant="media"
                        size="sm"
                        tooltipPlacement="top"
                        className="size-6"
                        onClick={() => onSendToWorkflow([image.id])}
                        label={t("Workflows")}
                      >
                        <Layers size={12} aria-hidden="true" />
                      </IconButton>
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
