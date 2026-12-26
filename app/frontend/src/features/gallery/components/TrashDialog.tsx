import { CircleAlert, LoaderCircle, RotateCcw, Trash2 } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";

import { Modal } from "../../../components/Modal";
import type { NotificationInput } from "../../../hooks/useNotifications";
import { useI18n } from "../../../i18n";
import { api, errorMessage, isAbortError } from "../../../lib/api";
import { fileName, formatBytes, formatRelativeTime } from "../../../lib/format";
import type { TrashListResponse } from "../../../types/api";

interface TrashDialogProps {
  onClose: () => void;
  /** Called after images return to the gallery. */
  onRestored: () => void;
  onNotify: (input: NotificationInput) => void;
}

type Busy = "restore" | "purge" | "empty" | null;
type Confirm = "purge" | "empty" | null;

export function TrashDialog({ onClose, onRestored, onNotify }: TrashDialogProps) {
  const { locale, t } = useI18n();
  const [listing, setListing] = useState<TrashListResponse | null>(null);
  const [error, setError] = useState<unknown>(null);
  const [selected, setSelected] = useState<ReadonlySet<string>>(new Set());
  const [busy, setBusy] = useState<Busy>(null);
  const [confirm, setConfirm] = useState<Confirm>(null);
  const keepRef = useRef<HTMLButtonElement>(null);

  const load = useCallback(async (signal?: AbortSignal) => {
    try {
      const next = await api.trash(signal);
      setListing(next);
      setError(null);
      setSelected((current) => {
        const ids = new Set(next.entries.map((entry) => entry.id));
        return new Set([...current].filter((id) => ids.has(id)));
      });
    } catch (caught) {
      if (!isAbortError(caught)) setError(caught);
    }
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    void load(controller.signal);
    return () => controller.abort();
  }, [load]);

  useEffect(() => {
    if (confirm) keepRef.current?.focus();
  }, [confirm]);

  const entries = listing?.entries ?? [];
  const selectedIds = entries.filter((entry) => selected.has(entry.id)).map((entry) => entry.id);
  const count = selectedIds.length;

  const toggle = (id: string) =>
    setSelected((current) => {
      const next = new Set(current);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });

  const run = async (kind: Exclude<Busy, null>) => {
    setBusy(kind);
    setConfirm(null);
    try {
      if (kind === "restore") {
        const result = await api.restoreTrash(selectedIds);
        if (result.restored.length) {
          onRestored();
          onNotify({
            tone: "success",
            title: t("Restored {count} to the gallery.", {
              count: result.restored.length.toLocaleString(locale),
            }),
          });
        }
        if (result.conflicts.length) {
          onNotify({
            tone: "info",
            title: t("{count} not restored: another file now has the same name.", {
              count: result.conflicts.length.toLocaleString(locale),
            }),
          });
        }
      } else if (kind === "purge") {
        await api.purgeTrash(selectedIds);
      } else {
        await api.emptyTrash();
      }
      setSelected(new Set());
      await load();
    } catch (caught) {
      onNotify({ tone: "error", title: t("Trash update failed"), description: errorMessage(caught, locale) });
    } finally {
      setBusy(null);
    }
  };

  const retentionDays = listing?.retention_days ?? 30;

  return (
    <Modal
      title={t("Trash")}
      description={t("Deleted images stay here for {days} days, then are removed for good.", {
        days: retentionDays.toLocaleString(locale),
      })}
      onClose={onClose}
      closeLabel={t("Close")}
      closeDisabled={busy !== null}
      className="modal--lg trash-dialog"
    >
      <div className="modal__body">
        {error !== null && listing === null ? (
          <p className="field__error">
            <CircleAlert size={14} aria-hidden="true" />
            {errorMessage(error, locale)}
          </p>
        ) : listing === null ? (
          <div className="empty-state empty-state--compact">
            <LoaderCircle className="spin" size={18} aria-hidden="true" />
            <p className="max-w-[46ch] text-muted">{t("Loading trash")}</p>
          </div>
        ) : entries.length === 0 ? (
          <div className="empty-state empty-state--compact">
            <span className="empty-state__icon">
              <Trash2 size={22} aria-hidden="true" />
            </span>
            <p className="max-w-[46ch] text-muted">{t("The trash is empty.")}</p>
          </div>
        ) : (
          <>
            <div className="surface-row surface-row--between text-muted text-xs">
              <span>
                {t("{count} in trash · {size}", {
                  count: listing.total.toLocaleString(locale),
                  size: formatBytes(listing.bytes),
                })}
              </span>
              <button
                type="button"
                className="text-button"
                onClick={() =>
                  setSelected(count === entries.length ? new Set() : new Set(entries.map((entry) => entry.id)))
                }
                disabled={busy !== null}
              >
                {count === entries.length ? t("Clear") : t("Select all")}
              </button>
            </div>
            <ul className="grid grid-cols-[repeat(auto-fill,minmax(132px,1fr))] gap-2.5 max-h-[min(52dvh,_480px)] m-0 p-0 overflow-auto list-none" aria-label={t("Trashed images")}>
              {entries.map((entry) => (
                <li key={entry.id}>
                  <button
                    type="button"
                    className={`surface-item trash-card grid gap-1 p-1.5 bg-surface-2 text-2xs ${
                      selected.has(entry.id)
                        ? "is-selected border-accent bg-surface-2 shadow-[0_0_0_1px_var(--accent)]"
                        : ""
                    }`.trim()}
                    aria-pressed={selected.has(entry.id)}
                    onClick={() => toggle(entry.id)}
                    disabled={busy !== null}
                    title={entry.path}
                  >
                    <img className="media-cover h-auto aspect-square bg-surface-3 rounded-xs" src={entry.urls.thumbnail} alt="" loading="lazy" decoding="async" />
                    <span className="u-truncate">{fileName(entry.path)}</span>
                    <span className="u-truncate text-muted">
                      {t("Deleted {time}", { time: formatRelativeTime(entry.deleted_at, locale) })}
                    </span>
                  </button>
                </li>
              ))}
            </ul>
          </>
        )}
        {listing !== null && entries.length > 0 && (
          <footer className="modal__footer modal__footer--divided [&_.text-button]:mr-auto [&>.button:first-child]:mr-auto">
            {confirm ? (
              <>
                <span className="mr-auto text-sm font-semibold">
                  {confirm === "empty"
                    ? t("Delete all {count} forever?", { count: entries.length.toLocaleString(locale) })
                    : t("Delete {count} forever?", { count: count.toLocaleString(locale) })}
                </span>
                <button type="button" className="button button--secondary button--small" ref={keepRef} onClick={() => setConfirm(null)}>
                  {t("Keep")}
                </button>
                <button
                  type="button"
                  className="button button--danger button--small"
                  onClick={() => void run(confirm)}
                >
                  <Trash2 size={14} aria-hidden="true" />
                  {t("Delete forever")}
                </button>
              </>
            ) : (
              <>
                <button
                  type="button"
                  className="button button--danger-quiet button--small"
                  onClick={() => setConfirm("empty")}
                  disabled={busy !== null}
                  aria-busy={busy === "empty"}
                >
                  {t("Empty trash")}
                </button>
                <button
                  type="button"
                  className="button button--danger-quiet button--small"
                  onClick={() => setConfirm("purge")}
                  disabled={count === 0 || busy !== null}
                  aria-busy={busy === "purge"}
                >
                  <Trash2 size={14} aria-hidden="true" />
                  {t("Delete forever")}
                </button>
                <button
                  type="button"
                  className="button button--primary button--small"
                  onClick={() => void run("restore")}
                  disabled={count === 0 || busy !== null}
                  aria-busy={busy === "restore"}
                >
                  {busy === "restore" ? (
                    <LoaderCircle className="spin" size={14} aria-hidden="true" />
                  ) : (
                    <RotateCcw size={14} aria-hidden="true" />
                  )}
                  {count > 0
                    ? t("Restore {count}", { count: count.toLocaleString(locale) })
                    : t("Restore selected")}
                </button>
              </>
            )}
          </footer>
        )}
      </div>
    </Modal>
  );
}
