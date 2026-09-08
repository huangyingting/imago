import {
  AlertTriangle,
  Check,
  ExternalLink,
  Info,
  Loader2,
  Maximize2,
  RefreshCw,
  X,
} from "lucide-react";
import {
  memo,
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
        description: t(
          "{defect} defect / {clean} clean across {total} images · {captured} training thumbnails captured",
          {
            defect: result.summary.defect.toLocaleString(locale),
            clean: result.summary.clean.toLocaleString(locale),
            total: result.summary.total.toLocaleString(locale),
            captured: result.captured.toLocaleString(locale),
          },
        ),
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

  return (
    <section className="labelling" aria-labelledby="labelling-title">
      <h1 id="labelling-title" className="sr-only">{t("Label")}</h1>
      <header className="labelling__head">
        <div className="labelling__summary">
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
          <Tooltip
            label={t(
              "Flag anatomical defects. Unflagged images are saved as clean.",
            )}
            placement="bottom"
          >
            <button
              type="button"
              className="field__info"
              aria-label={t("About labelling")}
            >
              <Info size={14} aria-hidden="true" />
            </button>
          </Tooltip>
        </div>
        <div className="labelling__actions">
          {confirmNewBatch ? (
            <div
              className="labelling__confirm"
              role="group"
              aria-label={t("Discard unsaved labels")}
            >
              <span>{t("Discard changes?")}</span>
              <button
                type="button"
                className="button button--danger button--small"
                onClick={() => void load()}
                disabled={loading || saving}
              >
                {t("Discard")}
              </button>
              <button
                type="button"
                className="text-button"
                onClick={() => setConfirmNewBatch(false)}
                disabled={loading || saving}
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
          disabled={loading || saving}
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
  onToggle: (path: string) => void;
  onClose: () => void;
}

function LabelPreview({
  image,
  flagged,
  disabled,
  onToggle,
  onClose,
}: LabelPreviewProps) {
  const { t } = useI18n();
  const [fullResolution, setFullResolution] = useState(false);
  const dialogRef = useRef<HTMLElement>(null);
  const preview = previewSource(image);
  useScrollLock(true);
  useDialogFocus(true, onClose, dialogRef);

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
        ref={dialogRef}
      >
        <header className="labelling-preview__bar">
          <div className="labelling-preview__title">
            <h2 id="labelling-preview-title">{image.path}</h2>
            <p>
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
            <button
              type="button"
              className={`button ${
                flagged ? "button--secondary" : "button--danger"
              }`}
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
            <Tooltip label={t("Close image preview")} placement="left">
              <button
                type="button"
                className="icon-button"
                onClick={onClose}
                aria-label={t("Close image preview")}
              >
                <X size={18} aria-hidden="true" />
              </button>
            </Tooltip>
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
