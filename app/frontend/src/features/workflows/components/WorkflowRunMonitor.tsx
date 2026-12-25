import {
  ArrowRight,
  Ban,
  Download,
  ExternalLink,
  Image as ImageIcon,
  MessagesSquare,
  Pencil,
  RefreshCw,
  RotateCcw,
  Sparkles,
  Trash2,
} from "lucide-react";
import { useEffect, useMemo, useState } from "react";

import { ImageDetailDrawer } from "../../../components/LazyImageDetailDrawer";
import { Select } from "../../../components/Select";
import { Tooltip } from "../../../components/Tooltip";
import { serviceLabel, useI18n } from "../../../i18n";
import { api, errorMessage } from "../../../lib/api";
import { formatDate } from "../../../lib/format";
import type {
  ComposerOptions,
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
import { downloadBlob, safeFileName } from "../../../lib/download";

interface WorkflowRunMonitorProps {
  runs: WorkflowRun[];
  templates: WorkflowTemplate[];
  selectedRunId: string | null;
  activeRun: WorkflowRun | null;
  loadingRuns: boolean;
  loadingDetail: boolean;
  modelBackends: Record<string, ModelBackend>;
  enhancementPresets?: ComposerOptions["enhancement"]["presets"];
  onSelectRun: (runId: string) => void;
  onRefresh: () => void;
  onRetryItem: (runId: string, index: number, prompt?: string) => Promise<void>;
  onRetryFailed?: (runId: string) => Promise<void>;
  onPromoteItems?: (
    runId: string,
    itemIndices?: number[],
    preset?: string,
  ) => Promise<void>;
  onCancelRun: (runId: string) => Promise<void>;
  onDeleteRun: (runId: string) => Promise<void>;
  onReuseRun: (run: WorkflowRun) => void;
  onChainRun: (
    run: WorkflowRun,
    targetTemplate: WorkflowTemplate,
    itemIndices?: number[],
  ) => Promise<void>;
  onSaveTemplatePreview?: (
    run: WorkflowRun,
    itemIndices?: number[],
  ) => Promise<void>;
  onOpenGallery: (outputPath: string) => void;
  onOpenChatEdit?: (imageId: string) => void;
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
  enhancementPresets = [],
  onSelectRun,
  onRefresh,
  onRetryItem,
  onRetryFailed,
  onPromoteItems,
  onCancelRun,
  onDeleteRun,
  onReuseRun,
  onChainRun,
  onSaveTemplatePreview,
  onOpenGallery,
  onOpenChatEdit,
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
  const [promotePreset, setPromotePreset] = useState("default");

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

  const failedRetryCount = useMemo(
    () =>
      (activeRun?.items ?? []).filter(
        (item) => item.state === "failed" || item.state === "cancelled",
      ).length,
    [activeRun],
  );

  const lightboxImages = useMemo(() => {
    const records: Array<{ itemIndex: number; image: NonNullable<WorkflowRunItem["outputs"][number]["image"]> }> = [];
    for (const item of activeRun?.items ?? []) {
      const latestPromoted =
        item.promoted_jobs && item.promoted_jobs.length > 0
          ? item.promoted_jobs[item.promoted_jobs.length - 1]
          : null;
      const promotedOutput =
        latestPromoted?.state === "succeeded"
          ? latestPromoted.outputs[0]
          : undefined;
      const image = (promotedOutput ?? item.outputs[0])?.image;
      if (image) {
        records.push({ itemIndex: item.index, image });
      }
    }
    return records;
  }, [activeRun]);

  const lightboxIndex = lightboxItem
    ? lightboxImages.findIndex((entry) => entry.itemIndex === lightboxItem.index)
    : -1;
  const activeLightboxEntry = lightboxIndex >= 0 ? lightboxImages[lightboxIndex] : null;
  const lightboxImageRecords = useMemo(
    () => lightboxImages.map((entry) => entry.image),
    [lightboxImages],
  );

  const promotableItems = useMemo(
    () =>
      succeededItems.filter((item) => {
        if (!item.draft || !item.job_id) return false;
        const latest =
          item.promoted_jobs && item.promoted_jobs.length > 0
            ? item.promoted_jobs[item.promoted_jobs.length - 1]
            : null;
        return latest?.state !== "queued" && latest?.state !== "running";
      }),
    [succeededItems],
  );

  const targetPromotableIndices = useMemo(() => {
    if (selectedItemIndices.length === 0) {
      return promotableItems.map((item) => item.index);
    }
    const picked = new Set(selectedItemIndices);
    return promotableItems
      .filter((item) => picked.has(item.index))
      .map((item) => item.index);
  }, [promotableItems, selectedItemIndices]);

  const handlePromote = async (indices?: number[], key = "promote") => {
    if (!activeRun || !onPromoteItems) return;
    setBusyKey(key);
    try {
      await onPromoteItems(activeRun.id, indices, promotePreset);
    } finally {
      setBusyKey(null);
    }
  };

  const activeTemplate = activeRun
    ? templateById.get(activeRun.template_id) ?? null
    : null;

  const handleSavePreview = async () => {
    if (!activeRun || !onSaveTemplatePreview) return;
    setBusyKey("save-preview");
    try {
      await onSaveTemplatePreview(
        activeRun,
        selectedItemIndices.length > 0 ? selectedItemIndices : undefined,
      );
    } finally {
      setBusyKey(null);
    }
  };

  const handleRetryAllFailed = async () => {
    if (!activeRun || !onRetryFailed) return;
    setBusyKey("retry-failed");
    try {
      await onRetryFailed(activeRun.id);
    } finally {
      setBusyKey(null);
    }
  };

  const downloadableImageIds = useMemo(
    () =>
      targetSucceededItems
        .map((item) => {
          const promoted =
            item.promoted_jobs && item.promoted_jobs.length > 0
              ? item.promoted_jobs[item.promoted_jobs.length - 1]
              : null;
          const output =
            promoted?.state === "succeeded" && promoted.outputs[0]
              ? promoted.outputs[0]
              : item.outputs[0];
          return output?.image?.id;
        })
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
      downloadBlob(archive, `${safeFileName(activeRun.name, "workflow-run")}-${downloadableImageIds.length}.zip`);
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
        errorMessage(error, locale),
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
          <Tooltip label={t("Refresh runs")} placement="bottom">
            <button
              type="button"
              className="icon-button"
              aria-label={t("Refresh runs")}
              onClick={onRefresh}
              disabled={loadingRuns}
            >
              <RefreshCw size={15} aria-hidden="true" />
            </button>
          </Tooltip>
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
                {onRetryFailed && failedRetryCount > 0 && (
                  <button
                    type="button"
                    className="button button--secondary button--small"
                    disabled={busyKey === "retry-failed"}
                    onClick={() => void handleRetryAllFailed()}
                  >
                    <RotateCcw size={14} aria-hidden="true" />
                    <span>
                      {busyKey === "retry-failed"
                        ? t("Retrying…")
                        : t("Retry failed ({count})", {
                            count: failedRetryCount,
                          })}
                    </span>
                  </button>
                )}
                {onSaveTemplatePreview &&
                  activeTemplate &&
                  !activeTemplate.builtin &&
                  downloadableImageIds.length > 0 && (
                    <button
                      type="button"
                      className="button button--secondary button--small"
                      disabled={busyKey === "save-preview"}
                      onClick={() => void handleSavePreview()}
                    >
                      <ImageIcon size={14} aria-hidden="true" />
                      <span>
                        {busyKey === "save-preview"
                          ? t("Saving…")
                          : t("Save as preview")}
                      </span>
                    </button>
                  )}
                {downloadableImageIds.length > 0 && (
                  <button
                    type="button"
                    className="button button--secondary button--small"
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
                  className="button button--secondary button--small"
                  onClick={() => onReuseRun(activeRun)}
                >
                  <RotateCcw size={14} aria-hidden="true" />
                  <span>{t("Run again")}</span>
                </button>
                {activeRun.counts.queued > 0 && (
                  <button
                    type="button"
                    className="button button--secondary button--small"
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
                    className="button button--danger button--small"
                    disabled={busyKey === `delete:${activeRun.id}`}
                    onClick={() => handleDelete(activeRun.id)}
                  >
                    {t("Confirm delete")}
                  </button>
                ) : (
                  <Tooltip label={t("Delete run")} placement="bottom">
                    <button
                      type="button"
                      className="icon-button"
                      aria-label={t("Delete run")}
                      onClick={() => setConfirmDeleteId(activeRun.id)}
                    >
                      <Trash2 size={15} aria-hidden="true" />
                    </button>
                  </Tooltip>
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

            {onPromoteItems && promotableItems.length > 0 && (
              <div className="workflow-promote-bar">
                <div className="workflow-promote-bar__label">
                  <Sparkles size={14} aria-hidden="true" />
                  <span>
                    {selectedItemIndices.length > 0
                      ? t("Finish {count} selected draft(s) in 4K", {
                          count: targetPromotableIndices.length,
                        })
                      : t("Fast drafts ready — promote winners to 4K ({count})", {
                          count: promotableItems.length,
                        })}
                  </span>
                </div>
                <div className="workflow-promote-bar__controls">
                  <Select
                    compact
                    ariaLabel={t("Refinish pipeline")}
                    value={promotePreset}
                    disabled={busyKey === "promote"}
                    options={[
                      { value: "default", label: t("Default 4K") },
                      ...enhancementPresets.map((preset) => ({
                        value: preset.id,
                        label: serviceLabel(preset.label, locale, t),
                      })),
                    ]}
                    onChange={setPromotePreset}
                  />
                  <button
                    type="button"
                    className="button button--primary button--small"
                    disabled={
                      busyKey === "promote" ||
                      targetPromotableIndices.length === 0
                    }
                    onClick={() =>
                      void handlePromote(
                        selectedItemIndices.length > 0
                          ? targetPromotableIndices
                          : undefined,
                        "promote",
                      )
                    }
                  >
                    <Sparkles size={14} aria-hidden="true" />
                    <span>
                      {busyKey === "promote"
                        ? t("Queueing 4K…")
                        : selectedItemIndices.length > 0
                          ? t("Promote {count} to 4K", {
                              count: targetPromotableIndices.length,
                            })
                          : t("Promote all to 4K")}
                    </span>
                  </button>
                </div>
              </div>
            )}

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
                    <Select
                      compact
                      ariaLabel={t("Next workflow template")}
                      value={chainTargetId}
                      disabled={busyKey === "chain"}
                      options={chainTargets.map((tpl) => ({
                        value: tpl.id,
                        label: templateTitle(tpl, locale),
                      }))}
                      onChange={setChainTargetId}
                    />
                    <button
                      type="button"
                      className="button button--primary button--small"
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
                const latestPromoted =
                  item.promoted_jobs && item.promoted_jobs.length > 0
                    ? item.promoted_jobs[item.promoted_jobs.length - 1]
                    : null;
                const promotedOutput =
                  latestPromoted?.state === "succeeded"
                    ? latestPromoted.outputs[0]
                    : undefined;
                const primaryOutput = promotedOutput ?? item.outputs[0];
                const imageUrl =
                  primaryOutput?.image?.urls.thumbnail ??
                  primaryOutput?.image?.urls.image;
                const fullUrl = primaryOutput?.image?.urls.image;
                const retrying = busyKey === `retry:${item.index}`;
                const promotingThis = busyKey === `promote:${item.index}`;
                const canPromoteItem =
                  Boolean(onPromoteItems) &&
                  item.state === "succeeded" &&
                  Boolean(item.draft) &&
                  Boolean(item.job_id) &&
                  latestPromoted?.state !== "queued" &&
                  latestPromoted?.state !== "running";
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
                        <Tooltip label={t("Source photo")} placement="top">
                          <img
                            className="workflow-output-card__source-pip"
                            src={referenceThumbnailUrl(item.source_reference_id)}
                            alt={t("Source photo")}
                          />
                        </Tooltip>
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
                        {item.draft && !latestPromoted && (
                          <span className="workflow-status-pill workflow-status-pill--draft">
                            {t("Base draft")}
                          </span>
                        )}
                        {latestPromoted && (
                          <span
                            className={`workflow-status-pill workflow-status-pill--${
                              latestPromoted.state === "succeeded"
                                ? "ok"
                                : latestPromoted.state === "failed"
                                  ? "err"
                                  : "live"
                            }`}
                          >
                            {latestPromoted.state === "succeeded"
                              ? t("4K Ready")
                              : latestPromoted.state === "running"
                                ? t("4K Upscaling…")
                                : latestPromoted.state === "queued"
                                  ? t("4K Queued")
                                  : t("4K Failed")}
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
                              className="button button--secondary button--small"
                              onClick={() => setEditingIndex(null)}
                            >
                              {t("Cancel")}
                            </button>
                            <button
                              type="button"
                              className="button button--primary button--small"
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
                        {canPromoteItem && !promotedOutput && (
                          <button
                            type="button"
                            className="button button--primary button--small"
                            disabled={promotingThis}
                            onClick={() =>
                              void handlePromote(
                                [item.index],
                                `promote:${item.index}`,
                              )
                            }
                          >
                            <Sparkles size={13} aria-hidden="true" />
                            <span>
                              {promotingThis
                                ? t("Queueing 4K…")
                                : t("Finish in 4K")}
                            </span>
                          </button>
                        )}
                        {onOpenChatEdit && primaryOutput?.image?.id && (
                          <Tooltip label={t("Chat edit")} placement="top">
                            <button
                              type="button"
                              className="icon-button"
                              aria-label={t("Chat edit")}
                              onClick={() =>
                                onOpenChatEdit(primaryOutput.image!.id)
                              }
                            >
                              <MessagesSquare size={13} aria-hidden="true" />
                            </button>
                          </Tooltip>
                        )}
                        <button
                          type="button"
                          className="button button--secondary button--small"
                          disabled={retrying || item.state === "running"}
                          onClick={() => handleRetry(item.index)}
                        >
                          <RotateCcw size={13} aria-hidden="true" />
                          <span>{retrying ? t("Retrying…") : t("Retry")}</span>
                        </button>
                        <Tooltip label={t("Edit prompt & retry")} placement="top">
                          <button
                            type="button"
                            className="icon-button"
                            aria-label={t("Edit prompt & retry")}
                            disabled={retrying || item.state === "running"}
                            onClick={() => {
                              setEditingIndex(item.index);
                              setEditingPrompt(item.prompt);
                            }}
                          >
                            <Pencil size={13} aria-hidden="true" />
                          </button>
                        </Tooltip>
                        {primaryOutput && (
                          <Tooltip label={t("Open in Gallery")} placement="top">
                            <button
                              type="button"
                              className="icon-button"
                              aria-label={t("Open in Gallery")}
                              onClick={() => onOpenGallery(primaryOutput.path)}
                            >
                              <ExternalLink size={13} aria-hidden="true" />
                            </button>
                          </Tooltip>
                        )}
                        {fullUrl && (
                          <a
                            className="button button--secondary button--small"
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

      {activeLightboxEntry && (
        <ImageDetailDrawer
          image={activeLightboxEntry.image}
          items={lightboxImageRecords}
          onSelectImage={(selected) => {
            const match = lightboxImages.find((entry) => entry.image.id === selected.id);
            if (!match) return;
            const nextItem = (activeRun?.items ?? []).find((it) => it.index === match.itemIndex) ?? null;
            setLightboxItem(nextItem);
          }}
          position={lightboxIndex + 1}
          total={lightboxImages.length}
          onPrevious={
            lightboxIndex > 0
              ? () => {
                  const prevIdx = lightboxImages[lightboxIndex - 1].itemIndex;
                  const nextItem = (activeRun?.items ?? []).find((it) => it.index === prevIdx) ?? null;
                  setLightboxItem(nextItem);
                }
              : null
          }
          onNext={
            lightboxIndex < lightboxImages.length - 1
              ? () => {
                  const nextIdx = lightboxImages[lightboxIndex + 1].itemIndex;
                  const nextItem = (activeRun?.items ?? []).find((it) => it.index === nextIdx) ?? null;
                  setLightboxItem(nextItem);
                }
              : null
          }
          onClose={() => setLightboxItem(null)}
          onDeleted={() => {
            setLightboxItem(null);
            onRefresh();
          }}
          onOpenChatEdit={onOpenChatEdit}
          onNotify={(input) =>
            onNotify?.(
              input.tone === "error"
                ? "error"
                : input.tone === "success"
                  ? "success"
                  : "info",
              input.title,
              input.description,
            )
          }
        />
      )}
    </div>
  );
}
