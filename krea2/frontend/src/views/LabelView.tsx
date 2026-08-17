import { AlertTriangle, Check, Loader2, RefreshCw } from "lucide-react";
import { useCallback, useEffect, useMemo, useState } from "react";

import { useNotifications } from "../hooks/useNotifications";
import { api, errorMessage } from "../lib/api";
import { GRID_THUMBNAIL_SIDES, thumbnailSrcSet, thumbnailUrl } from "../lib/images";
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
export function LabelView({ onNotify }: LabelViewProps) {
  const [batch, setBatch] = useState<LabelBatchResponse | null>(null);
  const [flagged, setFlagged] = useState<Set<string>>(new Set());
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(
    async (signal?: AbortSignal) => {
      setLoading(true);
      setError(null);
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
          `across ${result.summary.total} images`,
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
          />
        ))}
      </ul>
    </section>
  );
}

interface LabelTileProps {
  image: LabelCandidate;
  index: number;
  flagged: boolean;
  onToggle: (path: string) => void;
}

function LabelTile({ image, index, flagged, onToggle }: LabelTileProps) {
  return (
    <li className="labelling__cell">
      <button
        type="button"
        className={`labelling__tile ${flagged ? "is-flagged" : ""}`}
        aria-pressed={flagged}
        aria-label={`${flagged ? "Unflag" : "Flag"} ${image.path}`}
        onClick={() => onToggle(image.path)}
      >
        <img
          src={thumbnailUrl(image, GRID_THUMBNAIL_SIDES[0])}
          srcSet={thumbnailSrcSet(image)}
          sizes="(max-width: 900px) 33vw, 12vw"
          alt=""
          loading={index < 16 ? "eager" : "lazy"}
          decoding="async"
        />
        <span className="labelling__marker" aria-hidden="true">
          <AlertTriangle size={14} />
        </span>
      </button>
    </li>
  );
}
