import {
  CircleAlert,
  Download,
  FileJson2,
  ImageIcon,
  LoaderCircle,
  Maximize2,
  Trash2,
  X,
} from "lucide-react";
import {
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";

import { ApiError, api, errorMessage } from "../lib/api";
import {
  fileName,
  formatBytes,
  formatDate,
  formatSeed,
  sentenceCase,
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

interface ImageDetailDrawerProps {
  image: ImageRecord;
  onClose: () => void;
  onDeleted: (image: ImageRecord) => void;
  onToast: (message: string, tone?: "success" | "error" | "info") => void;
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

interface MetadataSummary {
  positivePrompt: string | null;
  negativePrompt: string | null;
  rows: Array<{ label: string; value: string }>;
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

  return {
    positivePrompt: stringValue(prompt?.positive),
    negativePrompt: stringValue(prompt?.negative),
    rows: [
      { label: "Dimensions", value: `${width} × ${height}` },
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
  onDeleted,
  onToast,
}: ImageDetailDrawerProps) {
  const [metadata, setMetadata] = useState<GenerationData | null>(null);
  const [metadataLoading, setMetadataLoading] = useState(true);
  const [metadataMissing, setMetadataMissing] = useState(false);
  const [metadataError, setMetadataError] = useState<string | null>(null);
  const [confirmingDelete, setConfirmingDelete] = useState(false);
  const [deleting, setDeleting] = useState(false);
  const [deleteError, setDeleteError] = useState<string | null>(null);
  const [previewLoaded, setPreviewLoaded] = useState(false);
  const [fullRequested, setFullRequested] = useState(false);
  const [fullLoaded, setFullLoaded] = useState(false);
  const closeRef = useRef<HTMLButtonElement>(null);
  const confirmRef = useRef<HTMLButtonElement>(null);
  const dialogRef = useRef<HTMLElement>(null);
  const deletingRef = useRef(false);
  const summary = useMemo(
    () => summarizeMetadata(metadata, image),
    [image, metadata],
  );
  const placeholder = useMemo(() => placeholderSource(image), [image]);
  const preview = useMemo(() => previewSource(image), [image]);
  const offersFullResolution = hasFullResolution(image);

  useEffect(() => {
    setPreviewLoaded(false);
    setFullRequested(false);
    setFullLoaded(false);
  }, [image]);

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
  }, [image]);

  useEffect(() => {
    deletingRef.current = deleting;
  }, [deleting]);

  useEffect(() => {
    const bodyAlreadyLocked = document.body.classList.contains("modal-open");
    const previousFocus =
      document.activeElement instanceof HTMLElement
        ? document.activeElement
        : null;
    document.body.classList.add("modal-open");
    closeRef.current?.focus();
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape" && !deletingRef.current) {
        onClose();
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
        last?.focus();
      } else if (
        !event.shiftKey &&
        (document.activeElement === last ||
          !dialogRef.current?.contains(document.activeElement))
      ) {
        event.preventDefault();
        first?.focus();
      }
    };
    document.addEventListener("keydown", handleKeyDown);
    return () => {
      if (!bodyAlreadyLocked) {
        document.body.classList.remove("modal-open");
      }
      document.removeEventListener("keydown", handleKeyDown);
      previousFocus?.focus();
    };
  }, [onClose]);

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
      onToast("Image deleted from local storage.", "success");
      onDeleted(image);
    } catch (error) {
      const message = errorMessage(error);
      setDeleteError(message);
      onToast(message, "error");
    } finally {
      setDeleting(false);
    }
  };

  return (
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
        <div className="image-detail__visual">
          <div
            className={`viewer ${previewLoaded ? "is-preview-ready" : ""} ${
              fullLoaded ? "is-full-ready" : ""
            }`}
          >
            <div className="viewer__frame">
              <img
                className="viewer__layer viewer__layer--placeholder"
                src={placeholder.src}
                alt=""
                aria-hidden="true"
                decoding="async"
              />
              <img
                className={`viewer__layer viewer__layer--preview ${
                  previewLoaded ? "is-loaded" : ""
                }`}
                src={preview.src}
                width={preview.width}
                height={preview.height}
                alt={summary.positivePrompt ?? image.path}
                decoding="async"
                onLoad={() => setPreviewLoaded(true)}
              />
              {fullRequested && (
                <img
                  className={`viewer__layer viewer__layer--full ${
                    fullLoaded ? "is-loaded" : ""
                  }`}
                  src={image.urls.image}
                  alt=""
                  aria-hidden="true"
                  decoding="async"
                  onLoad={() => setFullLoaded(true)}
                />
              )}
            </div>
            <div className="viewer__bar">
              <span className="viewer__quality">
                {fullLoaded
                  ? `Full ${image.width} × ${image.height}`
                  : `Preview ${preview.width} × ${preview.height} WebP`}
              </span>
              {offersFullResolution && !fullLoaded && (
                <button
                  type="button"
                  className="viewer__button"
                  onClick={() => setFullRequested(true)}
                  disabled={fullRequested}
                >
                  {fullRequested ? (
                    <LoaderCircle size={13} className="spin" aria-hidden="true" />
                  ) : (
                    <Maximize2 size={13} aria-hidden="true" />
                  )}
                  {fullRequested
                    ? "Loading…"
                    : `Full · ${formatBytes(image.size)}`}
                </button>
              )}
            </div>
          </div>
          <div className="image-detail__visual-meta">
            <span className={`origin-badge origin-badge--${image.origin}`}>
              {image.origin === "job" ? "Studio" : "Source"}
            </span>
            <span>
              {image.width} × {image.height}
            </span>
          </div>
        </div>

        <aside className="image-detail__drawer">
          <div className="image-detail__header">
            <div>
              <p className="eyebrow">Generation detail</p>
              <h2 id="image-detail-title" title={image.path}>
                {fileName(image.path)}
              </h2>
            </div>
            <button
              type="button"
              className="icon-button"
              onClick={onClose}
              aria-label="Close image detail"
              ref={closeRef}
              disabled={deleting}
            >
              <X size={19} aria-hidden="true" />
            </button>
          </div>

          <div className="image-detail__actions">
            <a
              className="button button--primary"
              href={image.urls.image}
              download={fileName(image.path)}
            >
              <Download size={16} aria-hidden="true" />
              Download
            </a>
            <button
              type="button"
              className="button button--danger-quiet"
              onClick={() => setConfirmingDelete(true)}
              disabled={deleting}
            >
              <Trash2 size={16} aria-hidden="true" />
              Delete
            </button>
          </div>

          {confirmingDelete && (
            <div className="delete-confirmation" role="alert">
              <CircleAlert size={18} aria-hidden="true" />
              <div>
                <strong>Delete this image permanently?</strong>
                <p>This removes the local file and cannot be undone.</p>
                <div>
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
                      <LoaderCircle
                        size={15}
                        className="spin"
                        aria-hidden="true"
                      />
                    ) : (
                      <Trash2 size={15} aria-hidden="true" />
                    )}
                    {deleting ? "Deleting…" : "Delete permanently"}
                  </button>
                </div>
                {deleteError && <p className="field__error">{deleteError}</p>}
              </div>
            </div>
          )}

          <dl className="file-facts">
            <div>
              <dt>Modified</dt>
              <dd>{formatDate(image.modified_at)}</dd>
            </div>
            <div>
              <dt>File</dt>
              <dd>
                {image.format.toUpperCase()} · {formatBytes(image.size)}
              </dd>
            </div>
            <div>
              <dt>Origin</dt>
              <dd>{sentenceCase(image.origin)}</dd>
            </div>
            <div>
              <dt>Path</dt>
              <dd title={image.path}>{image.path}</dd>
            </div>
          </dl>

          <div className="detail-divider" />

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
              <section className="prompt-detail">
                <p className="eyebrow">Prompt</p>
                <p>
                  {summary.positivePrompt ?? "No positive prompt recorded."}
                </p>
                {summary.negativePrompt && (
                  <div>
                    <small>Negative prompt</small>
                    <p>{summary.negativePrompt}</p>
                  </div>
                )}
              </section>

              <dl className="metadata-grid">
                {summary.rows.map((row) => (
                  <div key={row.label}>
                    <dt>{row.label}</dt>
                    <dd title={row.value}>{row.value}</dd>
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
    </div>
  );
}
