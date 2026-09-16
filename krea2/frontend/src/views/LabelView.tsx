import {
  AlertTriangle,
  Check,
  ChevronLeft,
  ChevronRight,
  ExternalLink,
  Loader2,
  Maximize2,
  RefreshCw,
  X,
} from "lucide-react";
import {
  memo,
  type KeyboardEvent as ReactKeyboardEvent,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import { createPortal } from "react-dom";

import { Tooltip } from "../components/Tooltip";
import { useNotifications } from "../hooks/useNotifications";
import { useDialogFocus, useScrollLock } from "../hooks/useOverlay";
import { useI18n } from "../i18n";
import { api, errorMessage } from "../lib/api";
import {
  GRID_THUMBNAIL_SIDES,
  hasFullResolution,
  previewSource,
  thumbnailSrcSet,
  thumbnailUrl,
} from "../lib/images";
import type { LabelBatchResponse, LabelCandidate } from "../types/api";

const BATCH_SIZE = 64;

type Notify = ReturnType<typeof useNotifications>["notify"];

interface LabelViewProps {
  onNotify: Notify;
}

/**
 * Builds the labelled set the anatomy review is measured against.
 *
 * Every image in a saved batch is recorded, not just the flagged ones: a
 * detection rate is meaningless without the negatives that reveal false flags,
 * so the unflagged tiles are the more valuable half of the dataset.
 */
function LabelViewComponent({ onNotify }: LabelViewProps) {
  const { locale, t } = useI18n();
  const localeRef = useRef(locale);
  localeRef.current = locale;
  const [batch, setBatch] = useState<LabelBatchResponse | null>(null);
  const [flagged, setFlagged] = useState<Set<string>>(new Set());
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [selected, setSelected] = useState<LabelCandidate | null>(null);
  const [confirmNewBatch, setConfirmNewBatch] = useState(false);
  const newBatchRef = useRef<HTMLButtonElement>(null);
  const confirmCancelRef = useRef<HTMLButtonElement>(null);
  const restoreNewBatchFocusRef = useRef(false);
  const focusAfterNewBatchRef = useRef(false);

  const load = useCallback(
    async (signal?: AbortSignal) => {
      setLoading(true);
      setError(null);
      setSelected(null);
      setConfirmNewBatch(false);
      try {
        const next = await api.labelBatch(BATCH_SIZE, false, signal);
        setBatch(next);
        // A revisited image keeps its recorded verdict so an existing defect
        // is not silently downgraded to clean by saving the batch again.
        setFlagged(
          new Set(
            next.images
              .filter((image) => image.verdict === "defect")
              .map((image) => image.path),
          ),
        );
      } catch (cause) {
        if (signal?.aborted) {
          return;
        }
        setError(errorMessage(cause, localeRef.current));
      } finally {
        if (!signal?.aborted) {
          setLoading(false);
        }
      }
    },
    [],
  );

  useEffect(() => {
    const controller = new AbortController();
    void load(controller.signal);
    return () => controller.abort();
  }, [load]);

  useEffect(() => {
    if (confirmNewBatch) {
      confirmCancelRef.current?.focus({ preventScroll: true });
    } else if (restoreNewBatchFocusRef.current) {
      restoreNewBatchFocusRef.current = false;
      newBatchRef.current?.focus({ preventScroll: true });
    }
  }, [confirmNewBatch]);

  useEffect(() => {
    if (!loading && focusAfterNewBatchRef.current) {
      focusAfterNewBatchRef.current = false;
      newBatchRef.current?.focus({ preventScroll: true });
    }
  }, [loading]);

  const toggle = useCallback((path: string) => {
    setFlagged((current) => {
      const next = new Set(current);
      if (next.has(path)) {
        next.delete(path);
      } else {
        next.add(path);
      }
      return next;
    });
  }, []);

  const images = batch?.images ?? [];
  const defects = useMemo(
    () => images.filter((image) => flagged.has(image.path)).length,
    [images, flagged],
  );
  const dirty = images.some(
    (image) => flagged.has(image.path) !== (image.verdict === "defect"),
  );

  const save = useCallback(async () => {
    if (!images.length) {
      return;
    }
    setSaving(true);
    try {
      const payload = images.map((image) => ({
        path: image.path,
        verdict: flagged.has(image.path) ? ("defect" as const) : ("clean" as const),
      }));
      const result = await api.saveLabels(payload);
      onNotify({
        key: "labels:saved",
        tone: "success",
        title: t("Saved {count} labels", {
          count: result.saved.toLocaleString(locale),
        }),
      });
      await load();
    } catch (cause) {
      onNotify({
        key: "labels:error",
        tone: "error",
        title: t("Could not save labels"),
        description: errorMessage(cause, locale),
      });
    } finally {
      setSaving(false);
    }
  }, [images, flagged, locale, onNotify, load, t]);

  const cancelNewBatch = useCallback(() => {
    restoreNewBatchFocusRef.current = true;
    setConfirmNewBatch(false);
  }, []);

  const discardAndLoad = useCallback(() => {
    focusAfterNewBatchRef.current = true;
    void load();
  }, [load]);

  const navigatePreview = useCallback(
    (destination: -1 | 1 | "first" | "last") => {
      setSelected((current) => {
        if (!current || !images.length) return current;
        const index = images.findIndex((image) => image.id === current.id);
        if (index < 0) return current;
        const next =
          destination === "first"
            ? 0
            : destination === "last"
              ? images.length - 1
              : Math.min(images.length - 1, Math.max(0, index + destination));
        return images[next] ?? current;
      });
    },
    [images],
  );

  const selectedIndex = selected
    ? images.findIndex((image) => image.id === selected.id)
    : -1;

  return (
    <section className="labelling" aria-labelledby="labelling-title">
      <header className="labelling__head">
        <div className="labelling__summary">
          <div className="labelling__intro">
            <h1 id="labelling-title">{t("Label")}</h1>
            <p>
              {t(
                "Flag anatomical defects. Unflagged images are saved as clean.",
              )}
            </p>
          </div>
          {batch && (
            <div className="labelling__stats" role="status">
              <strong>
                {t("{flagged} flagged · {clean} clean", {
                  flagged: defects.toLocaleString(locale),
                  clean: (images.length - defects).toLocaleString(locale),
                })}
              </strong>
              <span>
                {t("{labelled} labelled · {remaining} remaining", {
                  labelled: batch.summary.total.toLocaleString(locale),
                  remaining: batch.remaining.toLocaleString(locale),
                })}
              </span>
            </div>
          )}
        </div>
        <div className="labelling__actions">
          {confirmNewBatch ? (
            <div
              className="labelling__confirm"
              role="group"
              aria-label={t("Discard unsaved labels")}
              onKeyDown={(event: ReactKeyboardEvent<HTMLDivElement>) => {
                if (event.key !== "Escape" || event.defaultPrevented) return;
                event.preventDefault();
                event.stopPropagation();
                cancelNewBatch();
              }}
            >
              <span>{t("Discard changes?")}</span>
              <button
                type="button"
                className="button button--danger button--small"
                onClick={discardAndLoad}
                disabled={loading || saving}
              >
                {t("Discard")}
              </button>
              <button
                type="button"
                className="text-button"
                onClick={cancelNewBatch}
                disabled={loading || saving}
                ref={confirmCancelRef}
              >
                {t("Cancel")}
              </button>
            </div>
          ) : (
          <button
            type="button"
            className="button button--secondary"
            onClick={() => dirty ? setConfirmNewBatch(true) : void load()}
            disabled={loading || saving}
            aria-busy={loading}
            ref={newBatchRef}
          >
            <RefreshCw
              size={16}
              className={loading ? "spin" : undefined}
              aria-hidden={true}
            />
            <span>{t("New batch")}</span>
          </button>
          )}
          <button
            type="button"
            className="button button--primary"
            onClick={() => void save()}
            disabled={loading || saving || !images.length}
            aria-describedby="labelling-save-hint"
            aria-busy={saving}
          >
            {saving ? (
              <Loader2 size={16} aria-hidden={true} className="spin" />
            ) : (
              <Check size={16} aria-hidden={true} />
            )}
            <span>
              {t("Save {count} labels", {
                count: images.length.toLocaleString(locale),
              })}
            </span>
          </button>
        </div>
      </header>
      <p id="labelling-save-hint" className="sr-only">
        {t("Unflagged images are saved as clean.")}
      </p>

      {error && (
        <p className="labelling__error" role="alert">
          <AlertTriangle size={16} aria-hidden={true} /> {error}
        </p>
      )}

      {loading && !images.length ? (
        <p className="labelling__empty">{t("Loading a batch…")}</p>
      ) : null}

      {!loading && !images.length && !error ? (
        <p className="labelling__empty">
          {t(
            "Every image has been labelled. Generate more, or reload to revisit.",
          )}
        </p>
      ) : null}

      <ul className="labelling__grid">
        {images.map((image, index) => (
          <LabelTile
            key={image.id}
            image={image}
            index={index}
            flagged={flagged.has(image.path)}
            onToggle={toggle}
            onPreview={setSelected}
            disabled={loading || saving}
          />
        ))}
      </ul>

      {selected && (
        <LabelPreview
          image={selected}
          flagged={flagged.has(selected.path)}
          onToggle={toggle}
          onClose={() => setSelected(null)}
          onNavigate={navigatePreview}
          disabled={loading || saving}
          position={selectedIndex + 1}
          total={images.length}
        />
      )}
    </section>
  );
}

export const LabelView = memo(LabelViewComponent);

interface LabelTileProps {
  image: LabelCandidate;
  index: number;
  flagged: boolean;
  disabled: boolean;
  onToggle: (path: string) => void;
  onPreview: (image: LabelCandidate) => void;
}

const LabelTile = memo(function LabelTile({
  image,
  index,
  flagged,
  disabled,
  onToggle,
  onPreview,
}: LabelTileProps) {
  const { t } = useI18n();
  return (
    <li className="labelling__cell">
      <button
        type="button"
        className={`labelling__tile ${flagged ? "is-flagged" : ""}`}
        aria-label={t("Preview {path}", { path: image.path })}
        onClick={() => onPreview(image)}
      >
        <img
          src={thumbnailUrl(image, GRID_THUMBNAIL_SIDES[0])}
          srcSet={thumbnailSrcSet(image)}
          sizes="(max-width: 900px) 33vw, 12vw"
          alt=""
          loading={index < 16 ? "eager" : "lazy"}
          decoding="async"
        />
      </button>
      <button
        type="button"
        className={`labelling__flag ${flagged ? "is-flagged" : ""}`}
        aria-pressed={flagged}
        disabled={disabled}
        aria-label={t(flagged ? "Unflag {path}" : "Flag {path}", {
          path: image.path,
        })}
        onClick={() => onToggle(image.path)}
      >
        <AlertTriangle size={14} aria-hidden="true" />
      </button>
    </li>
  );
});

interface LabelPreviewProps {
  image: LabelCandidate;
  flagged: boolean;
  disabled: boolean;
  position: number;
  total: number;
  onToggle: (path: string) => void;
  onClose: () => void;
  onNavigate: (destination: -1 | 1 | "first" | "last") => void;
}

function LabelPreview({
  image,
  flagged,
  disabled,
  position,
  total,
  onToggle,
  onClose,
  onNavigate,
}: LabelPreviewProps) {
  const { t } = useI18n();
  const [fullResolution, setFullResolution] = useState(false);
  const dialogRef = useRef<HTMLElement>(null);
  const flagRef = useRef<HTMLButtonElement>(null);
  const preview = previewSource(image);
  useScrollLock(true);
  useDialogFocus(true, onClose, dialogRef, flagRef);

  useEffect(() => {
    setFullResolution(false);
  }, [image.id]);

  useEffect(() => {
    const handleKeyDown = (event: KeyboardEvent) => {
      if (
        event.defaultPrevented
        || event.isComposing
        || event.altKey
        || event.ctrlKey
        || event.metaKey
      ) {
        return;
      }
      let destination: -1 | 1 | "first" | "last" | null = null;
      if (event.key === "ArrowLeft" || event.key === "PageUp") destination = -1;
      else if (event.key === "ArrowRight" || event.key === "PageDown") {
        destination = 1;
      } else if (event.key === "Home") destination = "first";
      else if (event.key === "End") destination = "last";
      if (destination === null) return;
      event.preventDefault();
      onNavigate(destination);
    };
    document.addEventListener("keydown", handleKeyDown);
    return () => document.removeEventListener("keydown", handleKeyDown);
  }, [onNavigate]);

  // Same containing-block trap as the detail dialog: the animated view wrapper
  // would otherwise capture this fixed overlay.
  return createPortal(
    <div
      className="lightbox"
      onMouseDown={(event) => {
        if (event.target === event.currentTarget) {
          onClose();
        }
      }}
    >
      <section
        className="labelling-preview"
        role="dialog"
        aria-modal="true"
        aria-labelledby="labelling-preview-title"
        aria-keyshortcuts="ArrowLeft ArrowRight PageUp PageDown Home End Escape"
        ref={dialogRef}
      >
        <header className="labelling-preview__bar">
          <div className="labelling-preview__title">
            <h2 id="labelling-preview-title">{image.path}</h2>
            <p>
              {position} / {total} ·{" "}
              {fullResolution
                ? t("Full {width} × {height}", {
                    width: image.width,
                    height: image.height,
                  })
                : t("Preview {width} × {height}", {
                    width: preview.width,
                    height: preview.height,
                  })}
            </p>
          </div>
          <div className="labelling-preview__tools">
            <Tooltip label={t("Previous image (←)")} placement="bottom">
              <button
                type="button"
                className="icon-button"
                aria-label={t("Previous image")}
                aria-keyshortcuts="ArrowLeft PageUp Home"
                disabled={position <= 1}
                onClick={() => onNavigate(-1)}
              >
                <ChevronLeft size={17} aria-hidden="true" />
              </button>
            </Tooltip>
            <Tooltip label={t("Next image (→)")} placement="bottom">
              <button
                type="button"
                className="icon-button"
                aria-label={t("Next image")}
                aria-keyshortcuts="ArrowRight PageDown End"
                disabled={position >= total}
                onClick={() => onNavigate(1)}
              >
                <ChevronRight size={17} aria-hidden="true" />
              </button>
            </Tooltip>
            <button
              type="button"
              className={`button ${
                flagged ? "button--secondary" : "button--danger"
              }`}
              ref={flagRef}
              aria-pressed={flagged}
              disabled={disabled}
              onClick={() => onToggle(image.path)}
            >
              {flagged ? (
                <Check size={16} aria-hidden="true" />
              ) : (
                <AlertTriangle size={16} aria-hidden="true" />
              )}
              <span>
                {flagged ? t("Flagged defect") : t("Flag defect")}
              </span>
            </button>
            {hasFullResolution(image) && !fullResolution && (
              <Tooltip
                label={t("Load full resolution")}
                placement="bottom"
              >
                <button
                  type="button"
                  className="icon-button"
                  onClick={() => setFullResolution(true)}
                  aria-label={t("Load full resolution")}
                >
                  <Maximize2 size={16} aria-hidden="true" />
                </button>
              </Tooltip>
            )}
            <Tooltip
              label={t("Open original in new tab")}
              placement="bottom"
            >
              <a
                className="icon-button"
                href={image.urls.image}
                target="_blank"
                rel="noreferrer"
                aria-label={t("Open original in new tab")}
              >
                <ExternalLink size={17} aria-hidden="true" />
              </a>
            </Tooltip>
            <button
              type="button"
              className="icon-button"
              onClick={onClose}
              aria-label={t("Close image preview")}
            >
              <X size={18} aria-hidden="true" />
            </button>
          </div>
        </header>
        <div className="labelling-preview__stage">
          <img
            className="labelling-preview__image"
            src={fullResolution ? image.urls.image : preview.src}
            width={fullResolution ? image.width : preview.width}
            height={fullResolution ? image.height : preview.height}
            alt={image.path}
            decoding="async"
          />
        </div>
      </section>
    </div>,
    document.body,
  );
}
