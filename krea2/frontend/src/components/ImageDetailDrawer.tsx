import {
  ChevronLeft,
  ChevronRight,
  CircleAlert,
  Copy,
  Download,
  FileJson2,
  Heart,
  ImageIcon,
  LoaderCircle,
  Maximize2,
  MessageSquareText,
  Sparkles,
  Trash2,
  X,
} from "lucide-react";
import {
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";

import { createPortal } from "react-dom";

import type { NotificationInput } from "../hooks/useNotifications";
import { lockScroll, unlockScroll } from "../hooks/useOverlay";
import { useSwipe } from "../hooks/useSwipe";
import { ApiError, api, errorMessage } from "../lib/api";
import {
  generationRemixFromMetadata,
  type GenerationRemix,
} from "../lib/generation";
import {
  fileName,
  formatBytes,
  formatDate,
  formatSeed,
} from "../lib/format";
import {
  hasFullResolution,
  placeholderSource,
  previewSource,
} from "../lib/images";
import type {
  GenerationData,
  ImageRecord,
} from "../types/api";
import { Tooltip } from "./Tooltip";

interface ImageDetailDrawerProps {
  image: ImageRecord;
  onClose: () => void;
  onRestoreFocus?: () => void;
  onDeleted: (image: ImageRecord) => void;
  onToggleFavorite?: (image: ImageRecord) => void;
  onRemix?: (remix: GenerationRemix) => void;
  onNotify: (input: NotificationInput) => void;
  onPrevious?: (() => void) | null;
  onNext?: (() => void) | null;
  position?: number;
  total?: number;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function stringValue(value: unknown): string | null {
  if (typeof value === "string" && value.trim()) {
    return value;
  }
  return null;
}

function displayValue(value: unknown): string {
  if (value === null || value === undefined || value === "") {
    return "—";
  }
  if (typeof value === "boolean") {
    return value ? "On" : "Off";
  }
  if (typeof value === "number") {
    return value.toLocaleString("en-US");
  }
  if (typeof value === "string") {
    return value;
  }
  return JSON.stringify(value);
}

type PromptTab = "recorded" | "described";

const PROMPT_TABS: Array<{ id: PromptTab; label: string }> = [
  { id: "recorded", label: "Recorded" },
  { id: "described", label: "Described" },
];

interface MetadataSummary {
  positivePrompt: string | null;
  negativePrompt: string | null;
  negativeApplied: boolean;
  negativeDetail: string;
  rows: Array<{ label: string; value: string }>;
}

function numberValue(value: unknown): number | null {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

export function describeNegativeUse(base: Record<string, unknown> | null): {
  applied: boolean;
  detail: string;
} {
  const guidance =
    base && isRecord(base.negative_guidance) ? base.negative_guidance : null;
  const cfg = numberValue(base?.cfg);
  const strength = numberValue(guidance?.strength) ?? 0;
  const steps =
    numberValue(guidance?.effective_steps) ?? numberValue(guidance?.steps) ?? 0;

  if (guidance?.enabled === true && strength > 0 && steps > 0) {
    return {
      applied: true,
      detail: `Negative guidance ${strength} for the first ${steps} ${
        steps === 1 ? "step" : "steps"
      }`,
    };
  }
  if (cfg !== null && cfg > 1) {
    return { applied: true, detail: `Classifier-free guidance at CFG ${cfg}` };
  }
  return {
    applied: false,
    detail:
      "Stored with the image but not applied: CFG is 1 and negative guidance is off.",
  };
}

function summarizeMetadata(
  data: GenerationData | null,
  image: ImageRecord,
): MetadataSummary {
  const prompt = data && isRecord(data.prompt) ? data.prompt : null;
  const base = data && isRecord(data.base) ? data.base : null;
  const models = data && isRecord(data.models) ? data.models : null;
  const imageData = data && isRecord(data.image) ? data.image : null;
  const seed = base?.seed;
  const width = imageData?.width ?? base?.width ?? image.width;
  const height = imageData?.height ?? base?.height ?? image.height;
  const negative = describeNegativeUse(base);

  return {
    positivePrompt: stringValue(prompt?.positive),
    negativePrompt: stringValue(prompt?.negative),
    negativeApplied: negative.applied,
    negativeDetail: negative.detail,
    rows: [
      // The header already carries the file's own dimensions, so only surface
      // the recorded render size when the two disagree (upscales, crops).
      ...(width !== image.width || height !== image.height
        ? [{ label: "Rendered at", value: `${width} × ${height}` }]
        : []),
      {
        label: "Seed",
        value:
          typeof seed === "number" || typeof seed === "string"
            ? formatSeed(seed)
            : "—",
      },
      { label: "Steps", value: displayValue(base?.steps) },
      { label: "CFG", value: displayValue(base?.cfg) },
      { label: "Sampler", value: displayValue(base?.sampler) },
      { label: "Scheduler", value: displayValue(base?.scheduler) },
      { label: "Model", value: displayValue(models?.diffusion) },
      { label: "Stage", value: displayValue(imageData?.stage) },
    ],
  };
}

export function ImageDetailDrawer({
  image,
  onClose,
  onRestoreFocus,
  onDeleted,
  onToggleFavorite,
  onRemix,
  onNotify,
  onPrevious = null,
  onNext = null,
  position,
  total,
}: ImageDetailDrawerProps) {
  const [metadata, setMetadata] = useState<GenerationData | null>(null);
  const [metadataLoading, setMetadataLoading] = useState(true);
  const [metadataMissing, setMetadataMissing] = useState(false);
  const [metadataError, setMetadataError] = useState<string | null>(null);
  const [confirmingDelete, setConfirmingDelete] = useState(false);
  const [deleting, setDeleting] = useState(false);
  const [deleteError, setDeleteError] = useState<string | null>(null);
  const [previewLoadedFor, setPreviewLoadedFor] = useState<string | null>(null);
  const [fullRequestedFor, setFullRequestedFor] = useState<string | null>(null);
  const [fullLoadedFor, setFullLoadedFor] = useState<string | null>(null);
  const [describing, setDescribing] = useState(false);
  const [description, setDescription] = useState<string | null>(null);
  const [descriptionError, setDescriptionError] = useState<string | null>(null);
  const [promptTab, setPromptTab] = useState<PromptTab>("recorded");
  const closeRef = useRef<HTMLButtonElement>(null);
  const confirmRef = useRef<HTMLButtonElement>(null);
  const dialogRef = useRef<HTMLElement>(null);
  const drawerRef = useRef<HTMLElement>(null);
  const deletingRef = useRef(false);
  const handlersRef = useRef({ onClose, onPrevious, onNext, onRestoreFocus });
  handlersRef.current = { onClose, onPrevious, onNext, onRestoreFocus };
  // Touch users get the same paging the arrow keys give the desktop.
  const swipe = useSwipe({
    onSwipeLeft: onNext,
    onSwipeRight: onPrevious,
    disabled: deleting,
  });
  const summary = useMemo(
    () => summarizeMetadata(metadata, image),
    [image, metadata],
  );
  const remix = useMemo(
    () =>
      metadata
        ? generationRemixFromMetadata(metadata, image.path)
        : null,
    [image.path, metadata],
  );
  const placeholder = useMemo(() => placeholderSource(image), [image]);
  const preview = useMemo(() => previewSource(image), [image]);
  const offersFullResolution = hasFullResolution(image);
  const imageRevision = `${image.id}:${image.revision}`;
  const previewLoaded = previewLoadedFor === imageRevision;
  const fullRequested = fullRequestedFor === imageRevision;
  const fullLoaded = fullLoadedFor === imageRevision;
  const hasDescription =
    describing || description !== null || descriptionError !== null;
  const activePromptTab: PromptTab = hasDescription ? promptTab : "recorded";

  useEffect(() => {
    setConfirmingDelete(false);
    setDeleteError(null);
    setDescription(null);
    setDescriptionError(null);
    setPromptTab("recorded");
    drawerRef.current?.scrollTo({ top: 0 });
  }, [imageRevision]);

  const copyText = (value: string, label: string) => {
    void navigator.clipboard
      ?.writeText(value)
      .then(() => onNotify({ tone: "success", title: `${label} copied` }))
      .catch(() =>
        onNotify({ tone: "error", title: `Could not copy the ${label.toLowerCase()}` }),
      );
  };

  const handleDescribe = async () => {
    setDescribing(true);
    setDescriptionError(null);
    // The prompt panel sits at the top of the side column; scroll it into view
    // so the result is never hidden below the fold.
    setPromptTab("described");
    drawerRef.current?.scrollTo({ top: 0 });
    try {
      const response = await api.describeCatalogImage(image.id);
      setDescription(response.description);
    } catch (error) {
      setDescriptionError(errorMessage(error));
    } finally {
      setDescribing(false);
    }
  };

  useEffect(() => {
    const controller = new AbortController();
    setMetadataLoading(true);
    setMetadata(null);
    setMetadataMissing(false);
    setMetadataError(null);
    void api
      .generationData(image.urls.generation_data, controller.signal)
      .then(setMetadata)
      .catch((error: unknown) => {
        if (error instanceof DOMException && error.name === "AbortError") {
          return;
        }
        if (
          error instanceof ApiError &&
          (error.code === "generation_data_not_found" || error.status === 404)
        ) {
          setMetadataMissing(true);
          return;
        }
        setMetadataError(errorMessage(error));
      })
      .finally(() => {
        if (!controller.signal.aborted) {
          setMetadataLoading(false);
        }
      });
    return () => controller.abort();
  }, [imageRevision, image.urls.generation_data]);

  useEffect(() => {
    deletingRef.current = deleting;
  }, [deleting]);

  useEffect(() => {
    const previousFocus =
      document.activeElement instanceof HTMLElement
        ? document.activeElement
        : null;
    lockScroll();
    closeRef.current?.focus({ preventScroll: true });
    const handleKeyDown = (event: KeyboardEvent) => {
      const { onClose: close, onPrevious: previous, onNext: next } =
        handlersRef.current;
      if (deletingRef.current) {
        return;
      }
      if (event.key === "Escape") {
        close();
        return;
      }
      if (event.key === "ArrowLeft" && previous) {
        event.preventDefault();
        previous();
        return;
      }
      if (event.key === "ArrowRight" && next) {
        event.preventDefault();
        next();
        return;
      }
      if (event.key !== "Tab") {
        return;
      }
      const focusable = [
        ...(dialogRef.current?.querySelectorAll<HTMLElement>(
          'a[href], button:not([disabled]), input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])',
        ) ?? []),
      ];
      if (focusable.length === 0) {
        event.preventDefault();
        return;
      }
      const first = focusable[0];
      const last = focusable.at(-1);
      if (
        event.shiftKey &&
        (document.activeElement === first ||
          !dialogRef.current?.contains(document.activeElement))
      ) {
        event.preventDefault();
        last?.focus({ preventScroll: true });
      } else if (
        !event.shiftKey &&
        (document.activeElement === last ||
          !dialogRef.current?.contains(document.activeElement))
      ) {
        event.preventDefault();
        first?.focus({ preventScroll: true });
      }
    };
    document.addEventListener("keydown", handleKeyDown);
    return () => {
      unlockScroll();
      document.removeEventListener("keydown", handleKeyDown);
      if (previousFocus?.isConnected) {
        previousFocus.focus({ preventScroll: true });
      } else {
        handlersRef.current.onRestoreFocus?.();
      }
    };
  }, []);

  useEffect(() => {
    if (confirmingDelete) {
      confirmRef.current?.focus();
    }
  }, [confirmingDelete]);

  const deleteImage = async () => {
    setDeleting(true);
    setDeleteError(null);
    try {
      await api.deleteImage(image.id);
      onNotify({
        tone: "success",
        title: "Image deleted",
        description: "The file was removed from local storage.",
      });
      onDeleted(image);
    } catch (error) {
      const message = errorMessage(error);
      setDeleteError(message);
      onNotify({
        tone: "error",
        title: "Could not delete that image",
        description: message,
      });
    } finally {
      setDeleting(false);
    }
  };

  /* Portalled to the body because the view wrapper animates a transform, and a
     transformed ancestor makes `position: fixed` resolve against that ancestor
     instead of the viewport — which parked this dialog below the fold and
     stretched it to the height of the gallery. */
  return createPortal(
    <div
      className="lightbox"
      onMouseDown={(event) => {
        if (event.target === event.currentTarget && !deleting) {
          onClose();
        }
      }}
    >
      <section
        className="image-detail"
        role="dialog"
        aria-modal="true"
        aria-labelledby="image-detail-title"
        ref={dialogRef}
      >
        <header className="image-detail__bar">
          {position !== undefined && total !== undefined && total > 0 && (
            <span className="image-detail__count">
              {position} / {total}
            </span>
          )}

          <div className="image-detail__title">
            <h2 id="image-detail-title">
              <Tooltip label={`${image.path} · click to copy`} placement="bottom">
                <button
                  type="button"
                  className="image-detail__path"
                  onClick={() => copyText(image.path, "Path")}
                >
                  {fileName(image.path)}
                </button>
              </Tooltip>
            </h2>
            {/* One identity line: the side panel no longer repeats any of it. */}
            <p>
              <span className={`origin-badge origin-badge--${image.origin}`}>
                {image.origin === "job" ? "Studio" : "Source"}
              </span>
              <span className="image-detail__facts">
                {image.width} × {image.height} · {image.format.toUpperCase()} ·{" "}
                {formatBytes(image.size)} · {formatDate(image.modified_at)}
              </span>
              <Tooltip
                label={
                  fullLoaded
                    ? "Showing the original file"
                    : `Showing a ${preview.width} × ${preview.height} WebP preview`
                }
                placement="bottom"
              >
                <span
                  className={`image-detail__layer ${
                    fullLoaded ? "is-full" : ""
                  }`.trim()}
                >
                  {fullLoaded ? "Full" : "Preview"}
                </span>
              </Tooltip>
            </p>
          </div>

          <div className="image-detail__tools">
            {remix && onRemix && (
              <button
                type="button"
                className="button button--primary button--small image-detail__remix"
                onClick={() => onRemix(remix)}
                aria-label="Remix in Studio"
              >
                <Sparkles size={15} aria-hidden="true" />
                <span>Remix</span>
              </button>
            )}
            {onToggleFavorite && (
              <Tooltip
                label={
                  image.favorite ? "Remove from saved" : "Save this image"
                }
                placement="bottom"
              >
                <button
                  type="button"
                  className={`icon-button icon-button--quiet ${
                    image.favorite ? "is-favorite" : ""
                  }`.trim()}
                  onClick={() => onToggleFavorite(image)}
                  aria-pressed={image.favorite === true}
                  aria-label={
                    image.favorite ? "Remove from saved" : "Save this image"
                  }
                >
                  <Heart size={17} aria-hidden="true" />
                </button>
              </Tooltip>
            )}
            <Tooltip
              label="Describe this image with Qwen"
              placement="bottom"
            >
              <button
                type="button"
                className="icon-button icon-button--quiet"
                onClick={handleDescribe}
                disabled={describing}
                aria-label="Describe this image"
              >
                {describing ? (
                  <LoaderCircle size={17} className="spin" aria-hidden="true" />
                ) : (
                  <MessageSquareText size={17} aria-hidden="true" />
                )}
              </button>
            </Tooltip>
            <span className="image-detail__tool-divider" aria-hidden="true" />
            {offersFullResolution && !fullLoaded && (
              <Tooltip
                label={`Load full resolution · ${formatBytes(image.size)}`}
                placement="bottom"
              >
                <button
                  type="button"
                  className="icon-button icon-button--quiet"
                  onClick={() => setFullRequestedFor(imageRevision)}
                  disabled={fullRequested}
                  aria-label={`Load full resolution, ${formatBytes(image.size)}`}
                >
                  {fullRequested ? (
                    <LoaderCircle size={17} className="spin" aria-hidden="true" />
                  ) : (
                    <Maximize2 size={17} aria-hidden="true" />
                  )}
                </button>
              </Tooltip>
            )}
            <Tooltip label="Download original" placement="bottom">
              <a
                className="icon-button icon-button--quiet"
                href={image.urls.image}
                download={fileName(image.path)}
                aria-label="Download original"
              >
                <Download size={17} aria-hidden="true" />
              </a>
            </Tooltip>
            <Tooltip label="Delete image" placement="bottom">
              <button
                type="button"
                className="icon-button icon-button--quiet icon-button--danger"
                onClick={() => setConfirmingDelete(true)}
                disabled={deleting}
                aria-label="Delete image"
              >
                <Trash2 size={17} aria-hidden="true" />
              </button>
            </Tooltip>
            <span className="image-detail__tool-divider" aria-hidden="true" />
            <Tooltip label="Close (Esc)" placement="bottom">
              <button
                type="button"
                className="icon-button"
                onClick={onClose}
                aria-label="Close image detail"
                ref={closeRef}
                disabled={deleting}
              >
                <X size={18} aria-hidden="true" />
              </button>
            </Tooltip>
          </div>
        </header>

        {confirmingDelete && (
          <div className="delete-confirmation" role="alert">
            <CircleAlert size={18} aria-hidden="true" />
            <div>
              <strong>Delete this image permanently?</strong>
              <p>This removes the local file and cannot be undone.</p>
              {deleteError && <p className="field__error">{deleteError}</p>}
            </div>
            <div className="delete-confirmation__actions">
              <button
                type="button"
                className="button button--secondary button--small"
                onClick={() => {
                  setConfirmingDelete(false);
                  setDeleteError(null);
                }}
                disabled={deleting}
              >
                Cancel
              </button>
              <button
                type="button"
                className="button button--danger button--small"
                onClick={() => void deleteImage()}
                disabled={deleting}
                ref={confirmRef}
              >
                {deleting ? (
                  <LoaderCircle size={15} className="spin" aria-hidden="true" />
                ) : (
                  <Trash2 size={15} aria-hidden="true" />
                )}
                {deleting ? "Deleting…" : "Delete permanently"}
              </button>
            </div>
          </div>
        )}

        <div className="image-detail__stage" {...swipe}>
          {(onPrevious || onNext) && (
            <>
              <Tooltip label="Previous image (←)" placement="right">
                <button
                  type="button"
                  className="image-detail__step image-detail__step--prev"
                  onClick={() => onPrevious?.()}
                  disabled={!onPrevious || deleting}
                  aria-label="Previous image"
                >
                  <ChevronLeft size={22} aria-hidden="true" />
                </button>
              </Tooltip>
              <Tooltip label="Next image (→)" placement="left">
                <button
                  type="button"
                  className="image-detail__step image-detail__step--next"
                  onClick={() => onNext?.()}
                  disabled={!onNext || deleting}
                  aria-label="Next image"
                >
                  <ChevronRight size={22} aria-hidden="true" />
                </button>
              </Tooltip>
            </>
          )}
          <div
            className={`viewer ${previewLoaded ? "is-preview-ready" : ""} ${
              fullLoaded ? "is-full-ready" : ""
            }`}
          >
            <div className="viewer__frame">
              <img
                key={`placeholder-${imageRevision}`}
                className="viewer__layer viewer__layer--placeholder"
                src={placeholder.src}
                alt=""
                aria-hidden="true"
                decoding="async"
              />
              <img
                key={`preview-${imageRevision}`}
                className={`viewer__layer viewer__layer--preview ${
                  previewLoaded ? "is-loaded" : ""
                }`}
                src={preview.src}
                width={preview.width}
                height={preview.height}
                alt={summary.positivePrompt ?? image.path}
                decoding="async"
                onLoad={() => setPreviewLoadedFor(imageRevision)}
              />
              {fullRequested && (
                <img
                  key={`full-${imageRevision}`}
                  className={`viewer__layer viewer__layer--full ${
                    fullLoaded ? "is-loaded" : ""
                  }`}
                  src={image.urls.image}
                  alt=""
                  aria-hidden="true"
                  decoding="async"
                  onLoad={() => setFullLoadedFor(imageRevision)}
                />
              )}
            </div>
          </div>
        </div>

        <aside className="image-detail__drawer" ref={drawerRef}>
          {/* One prompt surface with two sources, rather than two lookalike
              sections stacked on top of each other. */}
          <section className="prompt-panel" aria-label="Prompt">
            <div className="prompt-panel__head">
              <p className="eyebrow">Prompt</p>
              {hasDescription && (
                <div
                  className="segmented segmented--tight"
                  role="group"
                  aria-label="Prompt source"
                >
                  {PROMPT_TABS.map((tab) => (
                    <button
                      type="button"
                      key={tab.id}
                      className={`segmented__option ${
                        activePromptTab === tab.id ? "is-active" : ""
                      }`}
                      onClick={() => setPromptTab(tab.id)}
                      aria-pressed={activePromptTab === tab.id}
                    >
                      {tab.label}
                    </button>
                  ))}
                </div>
              )}
            </div>

            {activePromptTab === "described" ? (
              describing ? (
                <p className="prompt-panel__status">
                  <LoaderCircle size={15} className="spin" aria-hidden="true" />
                  Qwen is reading this image. It takes about a minute.
                </p>
              ) : descriptionError ? (
                <>
                  <p className="field__error">{descriptionError}</p>
                  <div className="prompt-panel__actions">
                    <button
                      type="button"
                      className="button button--secondary button--small"
                      onClick={handleDescribe}
                    >
                      Try again
                    </button>
                  </div>
                </>
              ) : (
                <>
                  <textarea
                    className="prompt-panel__text"
                    value={description ?? ""}
                    onChange={(event) => setDescription(event.target.value)}
                    rows={7}
                    aria-label="Described prompt"
                  />
                  <div className="prompt-panel__actions">
                    {onRemix && (
                      <button
                        type="button"
                        className="button button--primary button--small"
                        onClick={() =>
                          onRemix({
                            source: image.path,
                            values: {
                              prompt: description ?? "",
                              anatomyReview: false,
                            },
                          })
                        }
                        disabled={!description?.trim()}
                      >
                        <Sparkles size={15} aria-hidden="true" />
                        Use as prompt
                      </button>
                    )}
                    <button
                      type="button"
                      className="button button--secondary button--small"
                      onClick={() => copyText(description ?? "", "Prompt")}
                      disabled={!description?.trim()}
                    >
                      <Copy size={15} aria-hidden="true" />
                      Copy
                    </button>
                    <button
                      type="button"
                      className="button button--secondary button--small"
                      onClick={handleDescribe}
                    >
                      Describe again
                    </button>
                  </div>
                </>
              )
            ) : metadataLoading ? (
              <div className="skeleton skeleton--block" />
            ) : (
              <>
                <p className="prompt-panel__body">
                  {summary.positivePrompt ?? "No prompt recorded with this image."}
                </p>
                {summary.negativePrompt && (
                  <div>
                    <div className="prompt-panel__label">
                      <small>Negative prompt</small>
                      <span
                        className={`prompt-tag ${
                          summary.negativeApplied
                            ? "prompt-tag--active"
                            : "prompt-tag--idle"
                        }`}
                      >
                        {summary.negativeApplied ? "Applied" : "Not applied"}
                      </span>
                    </div>
                    <p className="prompt-panel__note">
                      {summary.negativeDetail}
                    </p>
                    <p
                      className={
                        summary.negativeApplied ? undefined : "is-inactive"
                      }
                    >
                      {summary.negativePrompt}
                    </p>
                  </div>
                )}
                <div className="prompt-panel__actions">
                  <button
                    type="button"
                    className="button button--secondary button--small"
                    onClick={() =>
                      copyText(summary.positivePrompt ?? "", "Prompt")
                    }
                    disabled={!summary.positivePrompt}
                  >
                    <Copy size={15} aria-hidden="true" />
                    Copy
                  </button>
                  <button
                    type="button"
                    className="button button--secondary button--small"
                    onClick={handleDescribe}
                    disabled={describing}
                  >
                    <MessageSquareText size={15} aria-hidden="true" />
                    Describe
                  </button>
                </div>
              </>
            )}
          </section>

          {metadataLoading ? (
            <div className="metadata-loading" aria-label="Loading metadata">
              <div className="skeleton skeleton--line skeleton--short" />
              <div className="skeleton skeleton--block" />
              <div className="skeleton skeleton--line" />
            </div>
          ) : metadataMissing ? (
            <div className="metadata-empty">
              <ImageIcon size={20} aria-hidden="true" />
              <div>
                <strong>No embedded generation data</strong>
                <p>The image is still available to view and download.</p>
              </div>
            </div>
          ) : metadataError ? (
            <div className="metadata-empty metadata-empty--error">
              <CircleAlert size={20} aria-hidden="true" />
              <div>
                <strong>Metadata unavailable</strong>
                <p>{metadataError}</p>
              </div>
            </div>
          ) : (
            <>
              <dl className="metadata-grid">
                {summary.rows.map((row) => (
                  <div key={row.label}>
                    <dt>{row.label}</dt>
                    <dd>{row.value}</dd>
                  </div>
                ))}
              </dl>

              {metadata && (
                <details className="raw-metadata">
                  <summary>
                    <FileJson2 size={16} aria-hidden="true" />
                    Raw generation data
                  </summary>
                  <pre>{JSON.stringify(metadata, null, 2)}</pre>
                </details>
              )}
            </>
          )}
        </aside>
      </section>
    </div>,
    document.body,
  );
}
