import {
  AlertTriangle,
  Check,
  ExternalLink,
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

import { useNotifications } from "../hooks/useNotifications";
import { useDialogFocus, useScrollLock } from "../hooks/useOverlay";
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
  const [batch, setBatch] = useState<LabelBatchResponse | null>(null);
  const [flagged, setFlagged] = useState<Set<string>>(new Set());
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [selected, setSelected] = useState<LabelCandidate | null>(null);

  const load = useCallback(
    async (signal?: AbortSignal) => {
      setLoading(true);
      setError(null);
      setSelected(null);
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
        setError(errorMessage(cause));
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
        title: `Saved ${result.saved} labels`,
        description:
          `${result.summary.defect} defect / ${result.summary.clean} clean ` +
          `across ${result.summary.total} images · ` +
          `${result.captured} training thumbnails captured`,
      });
      await load();
    } catch (cause) {
      onNotify({
        key: "labels:error",
        tone: "error",
        title: "Could not save labels",
        description: errorMessage(cause),
      });
    } finally {
      setSaving(false);
    }
  }, [images, flagged, onNotify, load]);

  return (
    <section className="labelling" aria-labelledby="labelling-title">
      <header className="labelling__head">
        <div>
          <p className="labelling__eyebrow">Dataset</p>
          <h1 id="labelling-title">Anatomy labelling</h1>
          <p className="labelling__hint">
            Flag every image with a real anatomical defect — a limb attached in
            the wrong place, a missing arm or leg, or a body part that belongs
            to nobody. Everything left unflagged is saved as clean.
          </p>
        </div>
        <div className="labelling__actions">
          <button
            type="button"
            className="button button--secondary"
            onClick={() => void load()}
            disabled={loading || saving}
          >
            <RefreshCw size={16} aria-hidden={true} />
            <span>New batch</span>
          </button>
          <button
            type="button"
            className="button button--primary"
            onClick={() => void save()}
            disabled={loading || saving || !images.length}
          >
            {saving ? (
              <Loader2 size={16} aria-hidden={true} className="spin" />
            ) : (
              <Check size={16} aria-hidden={true} />
            )}
            <span>{saving ? "Saving…" : `Save ${images.length} labels`}</span>
          </button>
        </div>
      </header>

      {batch && (
        <p className="labelling__stats" role="status">
          <strong>{defects}</strong> flagged in this batch ·{" "}
          <strong>{batch.summary.total}</strong> labelled overall (
          {batch.summary.defect} defect, {batch.summary.clean} clean) ·{" "}
          <strong>{batch.remaining}</strong> still unlabelled
        </p>
      )}

      {error && (
        <p className="labelling__error" role="alert">
          <AlertTriangle size={16} aria-hidden={true} /> {error}
        </p>
      )}

      {loading && !images.length ? (
        <p className="labelling__empty">Loading a batch…</p>
      ) : null}

      {!loading && !images.length && !error ? (
        <p className="labelling__empty">
          Every image has been labelled. Generate more, or reload to revisit.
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
          />
        ))}
      </ul>

      {selected && (
        <LabelPreview
          image={selected}
          flagged={flagged.has(selected.path)}
          onToggle={toggle}
          onClose={() => setSelected(null)}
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
  onToggle: (path: string) => void;
  onPreview: (image: LabelCandidate) => void;
}

const LabelTile = memo(function LabelTile({
  image,
  index,
  flagged,
  onToggle,
  onPreview,
}: LabelTileProps) {
  return (
    <li className="labelling__cell">
      <button
        type="button"
        className={`labelling__tile ${flagged ? "is-flagged" : ""}`}
        aria-label={`Preview ${image.path}`}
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
        aria-label={`${flagged ? "Unflag" : "Flag"} ${image.path}`}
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
  onToggle: (path: string) => void;
  onClose: () => void;
}

function LabelPreview({
  image,
  flagged,
  onToggle,
  onClose,
}: LabelPreviewProps) {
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
                ? `Full ${image.width} × ${image.height}`
                : `Preview ${preview.width} × ${preview.height}`}
            </p>
          </div>
          <div className="labelling-preview__tools">
            <button
              type="button"
              className={`button ${
                flagged ? "button--secondary" : "button--danger"
              }`}
              aria-pressed={flagged}
              onClick={() => onToggle(image.path)}
            >
              {flagged ? (
                <Check size={16} aria-hidden="true" />
              ) : (
                <AlertTriangle size={16} aria-hidden="true" />
              )}
              <span>{flagged ? "Flagged defect" : "Flag defect"}</span>
            </button>
            {hasFullResolution(image) && !fullResolution && (
              <button
                type="button"
                className="button button--secondary"
                onClick={() => setFullResolution(true)}
                aria-label="Load full resolution"
              >
                <Maximize2 size={16} aria-hidden="true" />
                <span>Load full resolution</span>
              </button>
            )}
            <a
              className="icon-button"
              href={image.urls.image}
              target="_blank"
              rel="noreferrer"
              aria-label="Open original in new tab"
            >
              <ExternalLink size={17} aria-hidden="true" />
            </a>
            <button
              type="button"
              className="icon-button"
              onClick={onClose}
              aria-label="Close image preview"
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
