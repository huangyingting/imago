import {
  ArrowRight,
  Ban,
  Download,
  ExternalLink,
  Pencil,
  RefreshCw,
  RotateCcw,
  Trash2,
  X,
} from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";

import { useDialogFocus, useScrollLock } from "../../../hooks/useOverlay";
import { useI18n } from "../../../i18n";
import { api } from "../../../lib/api";
import { formatDate } from "../../../lib/format";
import type {
  ModelBackend,
  WorkflowRun,
  WorkflowRunItem,
  WorkflowRunStatus,
  WorkflowTemplate,
} from "../../../types/api";
import {
  chainTargetTemplates,
  modelDisplayName,
  referenceThumbnailUrl,
  runCompletedCount,
  templateTitle,
} from "../domain";

interface WorkflowRunMonitorProps {
  runs: WorkflowRun[];
  templates: WorkflowTemplate[];
  selectedRunId: string | null;
  activeRun: WorkflowRun | null;
  loadingRuns: boolean;
  loadingDetail: boolean;
  modelBackends: Record<string, ModelBackend>;
  onSelectRun: (runId: string) => void;
  onRefresh: () => void;
  onRetryItem: (runId: string, index: number, prompt?: string) => Promise<void>;
  onCancelRun: (runId: string) => Promise<void>;
  onDeleteRun: (runId: string) => Promise<void>;
  onReuseRun: (run: WorkflowRun) => void;
  onChainRun: (
    run: WorkflowRun,
    targetTemplate: WorkflowTemplate,
    itemIndices?: number[],
  ) => Promise<void>;
  onOpenGallery: (outputPath: string) => void;
  onNotify?: (
    tone: "success" | "error" | "info",
    title: string,
    detail?: string,
  ) => void;
}

function statusLabelKey(status: WorkflowRunStatus | string): string {
  switch (status) {
    case "queued":
      return "Queued";
    case "running":
      return "Running";
    case "completed":
    case "succeeded":
      return "Completed";
    case "completed_with_errors":
      return "Partial";
    case "failed":
      return "Failed";
    case "cancelled":
      return "Cancelled";
    default:
      return "Queued";
  }
}

function statusTone(status: string): string {
  switch (status) {
    case "completed":
    case "succeeded":
      return "ok";
    case "running":
      return "live";
    case "completed_with_errors":
      return "warn";
    case "failed":
      return "err";
    case "cancelled":
      return "muted";
    default:
      return "idle";
  }
}

export function WorkflowRunMonitor({
  runs,
  templates,
  selectedRunId,
  activeRun,
  loadingRuns,
  loadingDetail,
  modelBackends,
  onSelectRun,
  onRefresh,
  onRetryItem,
  onCancelRun,
  onDeleteRun,
  onReuseRun,
  onChainRun,
  onOpenGallery,
  onNotify,
}: WorkflowRunMonitorProps) {
  const { locale, t } = useI18n();
  const [search, setSearch] = useState("");
  const [busyKey, setBusyKey] = useState<string | null>(null);
  const [editingIndex, setEditingIndex] = useState<number | null>(null);
  const [editingPrompt, setEditingPrompt] = useState("");
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null);
  const [lightboxItem, setLightboxItem] = useState<WorkflowRunItem | null>(null);
  const [chainTargetId, setChainTargetId] = useState("");
  const [selectedItemIndices, setSelectedItemIndices] = useState<number[]>([]);

  const templateById = useMemo(
    () => new Map(templates.map((tpl) => [tpl.id, tpl])),
    [templates],
  );

  const succeededItems = useMemo(
    () =>
      (activeRun?.items ?? []).filter(
        (item) => item.state === "succeeded" && item.outputs.length > 0,
      ),
    [activeRun],
  );

  useEffect(() => {
    setSelectedItemIndices([]);
  }, [activeRun?.id]);

  useEffect(() => {
    const valid = new Set(succeededItems.map((item) => item.index));
    setSelectedItemIndices((prev) => {
      const next = prev.filter((idx) => valid.has(idx));
      return next.length === prev.length ? prev : next;
    });
  }, [succeededItems]);

  const chainTargets = useMemo(
    () => (activeRun ? chainTargetTemplates(activeRun, templates) : []),
    [templates, activeRun],
  );

  useEffect(() => {
    if (chainTargets.length === 0) {
      setChainTargetId("");
      return;
    }
    setChainTargetId((current) =>
      chainTargets.some((tpl) => tpl.id === current) ? current : chainTargets[0].id,
    );
  }, [chainTargets]);

  const toggleItemSelection = (index: number) => {
    setSelectedItemIndices((prev) =>
      prev.includes(index) ? prev.filter((i) => i !== index) : [...prev, index],
    );
  };

  const targetSucceededItems = useMemo(() => {
    if (selectedItemIndices.length === 0) return succeededItems;
    const picked = new Set(selectedItemIndices);
    return succeededItems.filter((item) => picked.has(item.index));
  }, [succeededItems, selectedItemIndices]);

  const downloadableImageIds = useMemo(
    () =>
      targetSucceededItems
        .map((item) => item.outputs[0]?.image?.id)
        .filter((id): id is string => Boolean(id)),
    [targetSucceededItems],
  );

  const handleChain = async () => {
    if (!activeRun || !chainTargetId) return;
    const target = chainTargets.find((tpl) => tpl.id === chainTargetId);
    if (!target) return;
    setBusyKey("chain");
    try {
      await onChainRun(
        activeRun,
        target,
        selectedItemIndices.length > 0 ? selectedItemIndices : undefined,
      );
    } finally {
      setBusyKey(null);
    }
  };

  const handleDownloadZip = async () => {
    if (!activeRun || downloadableImageIds.length === 0) return;
    setBusyKey("zip");
    try {
      const archive = await api.archiveImages(downloadableImageIds);
      const url = URL.createObjectURL(archive);
      const anchor = document.createElement("a");
      const safeName = activeRun.name
        .toLowerCase()
        .replace(/[^a-z0-9_-]+/g, "-")
        .replace(/^-+|-+$/g, "") || "workflow-run";
      anchor.href = url;
      anchor.download = `${safeName}-${downloadableImageIds.length}.zip`;
      document.body.append(anchor);
      anchor.click();
      anchor.remove();
      window.setTimeout(() => URL.revokeObjectURL(url), 30_000);
      onNotify?.(
        "success",
        t("Downloading {count} image(s) as ZIP", {
          count: downloadableImageIds.length,
        }),
      );
    } catch (error) {
      onNotify?.(
        "error",
        t("Could not download ZIP"),
        error instanceof Error ? error.message : String(error),
      );
    } finally {
      setBusyKey(null);
    }
  };

  const filteredRuns = useMemo(() => {
    const query = search.trim().toLowerCase();
    if (!query) return runs;
    return runs.filter(
      (run) =>
        run.name.toLowerCase().includes(query) ||
        run.template_name.toLowerCase().includes(query),
    );
  }, [runs, search]);

  const handleRetry = async (index: number, prompt?: string) => {
    if (!activeRun) return;
    setBusyKey(`retry:${index}`);
    try {
      await onRetryItem(activeRun.id, index, prompt);
      if (editingIndex === index) {
        setEditingIndex(null);
      }
    } finally {
      setBusyKey(null);
    }
  };

  const handleCancel = async () => {
    if (!activeRun) return;
    setBusyKey("cancel");
    try {
      await onCancelRun(activeRun.id);
    } finally {
      setBusyKey(null);
    }
  };

  const handleDelete = async (runId: string) => {
    setBusyKey(`delete:${runId}`);
    try {
      await onDeleteRun(runId);
      setConfirmDeleteId(null);
    } finally {
      setBusyKey(null);
    }
  };

  const progressPercent = activeRun && activeRun.counts.total > 0
    ? Math.round((runCompletedCount(activeRun) / activeRun.counts.total) * 100)
    : 0;

  return (
    <div className="workflow-runs">
      <aside className="workflow-runs__list">
        <div className="workflow-runs__list-head">
          <input
            type="search"
            className="workflow-search"
            value={search}
            onChange={(event) => setSearch(event.target.value)}
            placeholder={t("Filter runs…")}
            aria-label={t("Filter runs…")}
          />
          <button
            type="button"
            className="icon-button"
            title={t("Refresh runs")}
            aria-label={t("Refresh runs")}
            onClick={onRefresh}
            disabled={loadingRuns}
          >
            <RefreshCw size={15} aria-hidden="true" />
          </button>
        </div>

        {filteredRuns.length === 0 ? (
          <div className="workflow-empty workflow-empty--compact">
            <p>
              {loadingRuns
                ? t("Loading runs…")
                : t("No workflow runs yet. Launch a template to get started.")}
            </p>
          </div>
        ) : (
          <ul className="workflow-run-items">
            {filteredRuns.map((run) => {
              const selected = run.id === selectedRunId;
              return (
                <li key={run.id}>
                  <button
                    type="button"
                    className={`workflow-run-nav ${selected ? "is-selected" : ""}`}
                    onClick={() => onSelectRun(run.id)}
                  >
                    <div className="workflow-run-nav__top">
                      <span className="workflow-run-nav__name">{run.name}</span>
                      <span
                        className={`workflow-status workflow-status--${statusTone(run.status)}`}
                      >
                        {t(statusLabelKey(run.status) as Parameters<typeof t>[0])}
                      </span>
                    </div>
                    <div className="workflow-run-nav__meta">
                      <span>{run.template_name}</span>
                      <span>
                        {run.counts.succeeded}/{run.counts.total}
                      </span>
                    </div>
                    <div className="workflow-run-nav__time">
                      {formatDate(run.created_at, {}, locale)}
                    </div>
                  </button>
                </li>
              );
            })}
          </ul>
        )}
      </aside>

      <section className="workflow-runs__detail">
        {!activeRun ? (
          <div className="workflow-empty">
            <p>
              {loadingDetail
                ? t("Loading run details…")
                : t("Select a workflow run to inspect its progress and outputs.")}
            </p>
          </div>
        ) : (
          <>
            <header className="workflow-run-head">
              <div className="workflow-run-head__info">
                <div className="workflow-run-head__title-row">
                  <h2>{activeRun.name}</h2>
                  <span
                    className={`workflow-status workflow-status--${statusTone(activeRun.status)}`}
                  >
                    {t(
                      statusLabelKey(activeRun.status) as Parameters<
                        typeof t
                      >[0],
                    )}
                  </span>
                </div>
                <p className="workflow-run-head__meta">
                  {(() => {
                    const tpl = templateById.get(activeRun.template_id);
                    return tpl ? templateTitle(tpl, locale) : activeRun.template_name;
                  })()}{" "}
                  · {modelDisplayName(activeRun.model, modelBackends)} ·{" "}
                  {formatDate(activeRun.created_at, {}, locale)}
                </p>
                {activeRun.variables &&
                  Object.values(activeRun.variables).some((v) => v.trim()) && (
                    <div className="workflow-run-head__vars">
                      {Object.entries(activeRun.variables)
                        .filter(([, value]) => value.trim())
                        .map(([key, value]) => (
                          <span key={key} className="workflow-var-chip">
                            {key}: {value}
                          </span>
                        ))}
                    </div>
                  )}
              </div>

              <div className="workflow-run-head__actions">
                {downloadableImageIds.length > 0 && (
                  <button
                    type="button"
                    className="button button--ghost button--sm"
                    disabled={busyKey === "zip"}
                    onClick={() => void handleDownloadZip()}
                  >
                    <Download size={14} aria-hidden="true" />
                    <span>
                      {busyKey === "zip"
                        ? t("Zipping…")
                        : selectedItemIndices.length > 0
                          ? t("Download {count} ZIP", {
                              count: downloadableImageIds.length,
                            })
                          : t("Download ZIP")}
                    </span>
                  </button>
                )}
                <button
                  type="button"
                  className="button button--ghost button--sm"
                  onClick={() => onReuseRun(activeRun)}
                >
                  <RotateCcw size={14} aria-hidden="true" />
                  <span>{t("Run again")}</span>
                </button>
                {activeRun.counts.queued > 0 && (
                  <button
                    type="button"
                    className="button button--ghost button--sm"
                    disabled={busyKey === "cancel"}
                    onClick={handleCancel}
                  >
                    <Ban size={14} aria-hidden="true" />
                    <span>{t("Cancel queued")}</span>
                  </button>
                )}
                {confirmDeleteId === activeRun.id ? (
                  <button
                    type="button"
                    className="button button--danger button--sm"
                    disabled={busyKey === `delete:${activeRun.id}`}
                    onClick={() => handleDelete(activeRun.id)}
                  >
                    {t("Confirm delete")}
                  </button>
                ) : (
                  <button
                    type="button"
                    className="icon-button"
                    title={t("Delete run")}
                    aria-label={t("Delete run")}
                    onClick={() => setConfirmDeleteId(activeRun.id)}
                  >
                    <Trash2 size={15} aria-hidden="true" />
                  </button>
                )}
              </div>
            </header>

            <div className="workflow-progress">
              <div
                className="workflow-progress__bar"
                role="progressbar"
                aria-valuenow={progressPercent}
                aria-valuemin={0}
                aria-valuemax={100}
              >
                <div
                  className="workflow-progress__fill"
                  style={{ width: `${progressPercent}%` }}
                />
              </div>
              <div className="workflow-progress__counts">
                <span>
                  {t("{succeeded} of {total} succeeded", {
                    succeeded: activeRun.counts.succeeded,
                    total: activeRun.counts.total,
                  })}
                </span>
                {activeRun.counts.running > 0 && (
                  <span>
                    {t("{count} running", { count: activeRun.counts.running })}
                  </span>
                )}
                {activeRun.counts.queued > 0 && (
                  <span>
                    {t("{count} queued", { count: activeRun.counts.queued })}
                  </span>
                )}
                {activeRun.counts.failed > 0 && (
                  <span className="workflow-progress__err">
                    {t("{count} failed", { count: activeRun.counts.failed })}
                  </span>
                )}
              </div>
            </div>

            {succeededItems.length > 0 && (
              <div className="workflow-chain-bar">
                <div className="workflow-chain-bar__label">
                  <ArrowRight size={14} aria-hidden="true" />
                  <span>
                    {selectedItemIndices.length > 0
                      ? t("{selected} of {total} outputs selected", {
                          selected: selectedItemIndices.length,
                          total: succeededItems.length,
                        })
                      : t("Chain {count} output(s) to next template", {
                          count: succeededItems.length,
                        })}
                  </span>
                  <div className="workflow-chain-bar__select-tools">
                    <button
                      type="button"
                      className="text-button"
                      onClick={() =>
                        setSelectedItemIndices(
                          selectedItemIndices.length === succeededItems.length
                            ? []
                            : succeededItems.map((item) => item.index),
                        )
                      }
                    >
                      {selectedItemIndices.length === succeededItems.length
                        ? t("Clear selection")
                        : t("Select all")}
                    </button>
                  </div>
                </div>
                {chainTargets.length > 0 && (
                  <div className="workflow-chain-bar__controls">
                    <select
                      aria-label={t("Next workflow template")}
                      value={chainTargetId}
                      onChange={(event) => setChainTargetId(event.target.value)}
                      disabled={busyKey === "chain"}
                    >
                      {chainTargets.map((tpl) => (
                        <option key={tpl.id} value={tpl.id}>
                          {templateTitle(tpl, locale)}
                        </option>
                      ))}
                    </select>
                    <button
                      type="button"
                      className="button button--primary button--sm"
                      disabled={busyKey === "chain" || !chainTargetId}
                      onClick={handleChain}
                    >
                      <span>
                        {busyKey === "chain"
                          ? t("Preparing…")
                          : selectedItemIndices.length > 0
                            ? t("Chain {count} selected", {
                                count: selectedItemIndices.length,
                              })
                            : t("Chain outputs")}
                      </span>
                    </button>
                  </div>
                )}
              </div>
            )}

            <div className="workflow-output-grid">
              {(activeRun.items ?? []).map((item) => {
                const primaryOutput = item.outputs[0];
                const imageUrl =
                  primaryOutput?.image?.urls.thumbnail ??
                  primaryOutput?.image?.urls.image;
                const fullUrl = primaryOutput?.image?.urls.image;
                const retrying = busyKey === `retry:${item.index}`;
                const isEditing = editingIndex === item.index;
                const canSelect =
                  item.state === "succeeded" && item.outputs.length > 0;
                const isSelected = selectedItemIndices.includes(item.index);
                return (
                  <article
                    key={item.index}
                    className={`workflow-output-card ${isSelected ? "is-selected" : ""}`}
                  >
                    <div className="workflow-output-card__media">
                      {canSelect && (
                        <label
                          className="workflow-output-card__select"
                          onClick={(event) => event.stopPropagation()}
                        >
                          <input
                            type="checkbox"
                            checked={isSelected}
                            aria-label={t("Select {label}", {
                              label: item.label,
                            })}
                            onChange={() => toggleItemSelection(item.index)}
                          />
                        </label>
                      )}
                      {imageUrl ? (
                        <button
                          type="button"
                          className="workflow-output-card__preview-btn"
                          onClick={() => setLightboxItem(item)}
                          aria-label={t("Preview {label}", { label: item.label })}
                        >
                          <img src={imageUrl} alt={item.label} />
                        </button>
                      ) : (
                        <div className="workflow-output-card__placeholder">
                          <span
                            className={`workflow-status workflow-status--${statusTone(item.state)}`}
                          >
                            {t(
                              statusLabelKey(item.state) as Parameters<
                                typeof t
                              >[0],
                            )}
                          </span>
                        </div>
                      )}
                      {item.source_reference_id && (
                        <img
                          className="workflow-output-card__source-pip"
                          src={referenceThumbnailUrl(item.source_reference_id)}
                          alt={t("Source photo")}
                          title={t("Source photo")}
                        />
                      )}
                    </div>

                    <div className="workflow-output-card__body">
                      <div className="workflow-output-card__head">
                        <strong className="workflow-output-card__label">
                          {item.label}
                        </strong>
                        <span
                          className={`workflow-status workflow-status--${statusTone(item.state)}`}
                        >
                          {t(
                            statusLabelKey(item.state) as Parameters<typeof t>[0],
                          )}
                        </span>
                      </div>

                      <div className="workflow-output-card__meta">
                        <span>
                          {t("Seed")} {item.seed}
                        </span>
                        {item.attempts > 1 && (
                          <span>
                            {t("Attempt {count}", { count: item.attempts })}
                          </span>
                        )}
                      </div>

                      {item.error && (
                        <p className="workflow-inline-error" role="alert">
                          {item.error}
                        </p>
                      )}

                      {isEditing ? (
                        <div className="workflow-retry-editor">
                          <textarea
                            rows={3}
                            value={editingPrompt}
                            onChange={(event) =>
                              setEditingPrompt(event.target.value)
                            }
                          />
                          <div className="workflow-retry-editor__actions">
                            <button
                              type="button"
                              className="button button--ghost button--sm"
                              onClick={() => setEditingIndex(null)}
                            >
                              {t("Cancel")}
                            </button>
                            <button
                              type="button"
                              className="button button--primary button--sm"
                              disabled={retrying}
                              onClick={() =>
                                handleRetry(item.index, editingPrompt)
                              }
                            >
                              {retrying ? t("Retrying…") : t("Submit retry")}
                            </button>
                          </div>
                        </div>
                      ) : (
                        <p className="workflow-output-card__prompt">
                          {item.prompt || t("(Automatic background removal)")}
                        </p>
                      )}

                      <div className="workflow-output-card__actions">
                        <button
                          type="button"
                          className="button button--ghost button--sm"
                          disabled={retrying || item.state === "running"}
                          onClick={() => handleRetry(item.index)}
                        >
                          <RotateCcw size={13} aria-hidden="true" />
                          <span>{retrying ? t("Retrying…") : t("Retry")}</span>
                        </button>
                        <button
                          type="button"
                          className="icon-button"
                          title={t("Edit prompt & retry")}
                          aria-label={t("Edit prompt & retry")}
                          disabled={retrying || item.state === "running"}
                          onClick={() => {
                            setEditingIndex(item.index);
                            setEditingPrompt(item.prompt);
                          }}
                        >
                          <Pencil size={13} aria-hidden="true" />
                        </button>
                        {primaryOutput && (
                          <button
                            type="button"
                            className="icon-button"
                            title={t("Open in Gallery")}
                            aria-label={t("Open in Gallery")}
                            onClick={() => onOpenGallery(primaryOutput.path)}
                          >
                            <ExternalLink size={13} aria-hidden="true" />
                          </button>
                        )}
                        {fullUrl && (
                          <a
                            className="button button--ghost button--sm"
                            href={fullUrl}
                            target="_blank"
                            rel="noreferrer"
                          >
                            {t("Full size")}
                          </a>
                        )}
                      </div>
                    </div>
                  </article>
                );
              })}
            </div>
          </>
        )}
      </section>

      {lightboxItem?.outputs[0]?.image?.urls.image && (
        <WorkflowLightbox
          item={lightboxItem}
          src={lightboxItem.outputs[0].image.urls.image}
          onClose={() => setLightboxItem(null)}
        />
      )}
    </div>
  );
}

/** One run item's output, full size; Escape closes it and focus stays inside. */
function WorkflowLightbox({
  item,
  src,
  onClose,
}: {
  item: WorkflowRunItem;
  src: string;
  onClose: () => void;
}) {
  const { t } = useI18n();
  const dialogRef = useRef<HTMLDivElement>(null);
  useScrollLock(true);
  useDialogFocus(true, onClose, dialogRef);
  return (
    <div className="modal-backdrop" role="presentation" onClick={onClose}>
      <div
        className="modal workflow-lightbox"
        ref={dialogRef}
        role="dialog"
        aria-modal="true"
        aria-label={item.label}
        onClick={(event) => event.stopPropagation()}
      >
        <header className="workflow-lightbox__head">
          <strong>{item.label}</strong>
          <button
            type="button"
            className="icon-button"
            aria-label={t("Close")}
            onClick={onClose}
          >
            <X size={16} aria-hidden="true" />
          </button>
        </header>
        <img className="workflow-lightbox__img" src={src} alt={item.label} decoding="async" />
        <p className="workflow-lightbox__prompt">{item.prompt}</p>
      </div>
    </div>
  );
}
