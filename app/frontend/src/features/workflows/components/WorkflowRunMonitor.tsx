import {
  ArrowRight,
  Ban,
  Download,
  Image as ImageIcon,
  RefreshCw,
  RotateCcw,
  Sparkles,
  Trash2,
} from "lucide-react";
import { useEffect, useMemo, useState } from "react";

import { ImageDetailDrawer } from "../../../components/LazyImageDetailDrawer";
import { Select } from "../../../components/Select";
import { Tooltip } from "../../../components/Tooltip";
import { Badge, EmptyState, SearchInput } from "../../../components/ui";
import { serviceLabel, useI18n } from "../../../i18n";
import { api, errorMessage } from "../../../lib/api";
import { formatDate } from "../../../lib/format";
import type {
  ComposerOptions,
  ModelBackend,
  WorkflowRun,
  WorkflowRunItem,
  WorkflowTemplate,
} from "../../../types/api";
import {
  chainTargetTemplates,
  modelDisplayName,
  runCompletedCount,
  templateTitle,
} from "../domain";
import { downloadBlob, safeFileName } from "../../../lib/download";
import {
  WorkflowRunOutputGrid,
  statusLabelKey,
  statusTone,
} from "./WorkflowRunOutputGrid";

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
    <div className="workflow-runs grid grid-cols-[300px_minmax(0,1fr)] gap-4 items-start max-desktop:grid-cols-1">
      <aside className="surface-card gap-2.5">
        <div className="surface-row">
          <SearchInput
            className="flex-1 min-w-0 max-w-full max-tablet:w-full"
            value={search}
            onChange={setSearch}
            placeholder={t("Filter runs…")}
            ariaLabel={t("Filter runs…")}
            clearLabel={t("Clear")}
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
          <EmptyState
            as="div"
            inline
            description={
              loadingRuns
                ? t("Loading runs…")
                : t("No workflow runs yet. Launch a template to get started.")
            }
          />
        ) : (
          <ul className="list-none m-0 p-0 flex flex-col gap-1.5">
            {filteredRuns.map((run) => {
              const selected = run.id === selectedRunId;
              return (
                <li key={run.id}>
                  <button
                    type="button"
                    className={`surface-item flex-col items-stretch gap-1 py-2.5 px-[11px] ${selected ? "is-selected" : "border-transparent bg-transparent hover:bg-surface-2 hover:border-line-strong"}`}
                    onClick={() => onSelectRun(run.id)}
                  >
                    <div className="surface-row surface-row--between workflow-run-nav__top">
                      <span className="u-truncate text-sm font-medium">{run.name}</span>
                      <Badge tone={statusTone(run.status)} live={run.status === "running"}>
                        {t(statusLabelKey(run.status) as Parameters<typeof t>[0])}
                      </Badge>
                    </div>
                    <div className="flex justify-between text-2xs text-muted">
                      <span>{run.template_name}</span>
                      <span>
                        {run.counts.succeeded}/{run.counts.total}
                      </span>
                    </div>
                    <div className="text-2xs text-muted">
                      {formatDate(run.created_at, {}, locale)}
                    </div>
                  </button>
                </li>
              );
            })}
          </ul>
        )}
      </aside>

      <section className="flex flex-col gap-4">
        {!activeRun ? (
          <EmptyState
            as="div"
            compact
            description={
              loadingDetail
                ? t("Loading run details…")
                : t("Select a workflow run to inspect its progress and outputs.")
            }
          />
        ) : (
          <>
            <header className="surface-row surface-row--between surface-row--wrap items-start gap-3">
              <div className="flex-[1_1_280px] min-w-0">
                <div className="surface-row surface-row--wrap workflow-run-head__title-row gap-2.5">
                  <h2 className="m-0 text-lg text-ink">{activeRun.name}</h2>
                  <Badge tone={statusTone(activeRun.status)} live={activeRun.status === "running"}>
                    {t(
                      statusLabelKey(activeRun.status) as Parameters<
                        typeof t
                      >[0],
                    )}
                  </Badge>
                </div>
                <p className="mt-1 mx-0 mb-0 text-xs text-muted">
                  {(() => {
                    const tpl = templateById.get(activeRun.template_id);
                    return tpl ? templateTitle(tpl, locale) : activeRun.template_name;
                  })()}{" "}
                  · {modelDisplayName(activeRun.model, modelBackends)} ·{" "}
                  {formatDate(activeRun.created_at, {}, locale)}
                </p>
                {activeRun.variables &&
                  Object.values(activeRun.variables).some((v) => v.trim()) && (
                    <div className="flex flex-wrap gap-1.5 mt-1.5">
                      {Object.entries(activeRun.variables)
                        .filter(([, value]) => value.trim())
                        .map(([key, value]) => (
                          <span key={key} className="badge badge--neutral workflow-var-chip">
                            {key}: {value}
                          </span>
                        ))}
                    </div>
                  )}
              </div>

              <div className="surface-row surface-row--wrap workflow-run-head__actions">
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

            <div className="surface-stack gap-1.5">
              <div
                className="h-1.5 rounded-full bg-surface-2 overflow-hidden"
                role="progressbar"
                aria-valuenow={progressPercent}
                aria-valuemin={0}
                aria-valuemax={100}
              >
                <div
                  className="h-full bg-accent-fill transition-[width] duration-250 ease-default"
                  style={{ width: `${progressPercent}%` }}
                />
              </div>
              <div className="flex gap-3.5 flex-wrap text-xs text-muted">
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
                  <span className="text-hot">
                    {t("{count} failed", { count: activeRun.counts.failed })}
                  </span>
                )}
              </div>
            </div>

            {onPromoteItems && promotableItems.length > 0 && (
              <div className="surface-toolbar surface-toolbar--accent workflow-promote-bar">
                <div className="surface-toolbar__label workflow-promote-bar__label">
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
                <div className="surface-row surface-row--wrap [&_.select]:min-w-[180px] [&_.select]:max-w-[280px]">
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
              <div className="surface-toolbar surface-toolbar--accent workflow-chain-bar">
                <div className="surface-toolbar__label workflow-chain-bar__label">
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
                  <div className="surface-row surface-row--wrap workflow-chain-bar__select-tools">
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
                  <div className="surface-row surface-row--wrap [&_.select]:min-w-[210px] [&_.select]:max-w-[320px]">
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

            <WorkflowRunOutputGrid
              items={activeRun.items ?? []}
              busyKey={busyKey}
              canPromote={Boolean(onPromoteItems)}
              editingIndex={editingIndex}
              editingPrompt={editingPrompt}
              selectedItemIndices={selectedItemIndices}
              onToggleItemSelection={toggleItemSelection}
              onOpenLightbox={setLightboxItem}
              onStartEdit={(index, prompt) => {
                setEditingIndex(index);
                setEditingPrompt(prompt);
              }}
              onChangeEditingPrompt={setEditingPrompt}
              onCancelEdit={() => setEditingIndex(null)}
              onRetry={(index, prompt) => void handleRetry(index, prompt)}
              onPromote={(indices, key) => void handlePromote(indices, key)}
              onOpenGallery={onOpenGallery}
              onOpenChatEdit={onOpenChatEdit}
            />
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
