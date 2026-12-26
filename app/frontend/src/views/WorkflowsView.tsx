import { Info, Layers, Wand2 } from "lucide-react";
import { useCallback, useEffect, useState } from "react";

import { Tooltip } from "../components/Tooltip";
import { EmptyState, Notice } from "../components/ui";
import { TemplateEditorModal } from "../features/workflows/components/TemplateEditorModal";
import { WorkflowRunMonitor } from "../features/workflows/components/WorkflowRunMonitor";
import {
  WorkflowWizard,
  type WizardReusePayload,
} from "../features/workflows/components/WorkflowWizard";
import {
  isActiveRunStatus,
  templateTitle,
  declaredReferenceMode,
  uploadKindForSlot,
  WORKFLOW_RUN_STORAGE_KEY,
} from "../features/workflows/domain";
import { useI18n } from "../i18n";
import { useJobRefresh } from "../hooks/useJobRefresh";
import { useSelectedRecords } from "../hooks/useSelectedRecords";
import type { NotificationInput } from "../hooks/useNotifications";
import { api, errorMessage } from "../lib/api";
import { getActiveQueryClient } from "../lib/queryClient";
import { queryKeys } from "../lib/queryKeys";
import type {
  ComposerOptions,
  IdentityReference,
  IdentityReferencesResponse,
  ModelBackend,
  NumericRange,
  SizePresetOption,
  WorkflowRun,
  WorkflowTemplate,
  WorkflowTemplateDraft,
  WorkflowTemplatesResponse,
} from "../types/api";
import type { WorkflowFocus, WorkflowStagedImages } from "../types/workspace";

export type { WorkflowFocus, WorkflowStagedImages };

const loadRunList = (signal?: AbortSignal) =>
  api.workflowRuns(30, signal).then((response) => response.runs);
const loadRunRecord = (id: string, signal?: AbortSignal) =>
  api.workflowRun(id, signal).then((response) => response.run);

interface WorkflowsViewProps {
  jobsVersion: number;
  changedRunId?: string | null;
  streamLive?: boolean;
  focus: WorkflowFocus | null;
  onFocusHandled: (token: number) => void;
  stagedImages?: WorkflowStagedImages | null;
  onStagedImagesHandled?: (token: number) => void;
  onOpenGallery: (outputPath: string) => void;
  onOpenChatEdit?: (imageId: string) => void;
  onSelectedRunChange?: (runId: string | null) => void;
  onNotify: (input: NotificationInput) => void;
}

type WorkflowsTab = "wizard" | "runs";

export function WorkflowsView({
  jobsVersion,
  changedRunId = null,
  streamLive = false,
  focus,
  onFocusHandled,
  stagedImages = null,
  onStagedImagesHandled,
  onOpenGallery,
  onOpenChatEdit,
  onSelectedRunChange,
  onNotify,
}: WorkflowsViewProps) {
  const { locale, t } = useI18n();
  const cachedCatalog = getActiveQueryClient().getQueryData<WorkflowTemplatesResponse>(
    queryKeys.workflows.templates(),
  );
  const cachedRefs = getActiveQueryClient().getQueryData<IdentityReferencesResponse>(
    queryKeys.references.identity(),
  );
  const [tab, setTab] = useState<WorkflowsTab>("wizard");
  const [templates, setTemplates] = useState<WorkflowTemplate[]>(
    () => cachedCatalog?.templates ?? [],
  );
  const [modelBackends, setModelBackends] = useState<Record<string, ModelBackend>>(
    () => api.cachedDefaults()?.options.model_backends ?? {},
  );
  const [sizes, setSizes] = useState<SizePresetOption[]>(
    () => api.cachedDefaults()?.options.sizes ?? [],
  );
  const [enhancementPresets, setEnhancementPresets] = useState<
    ComposerOptions["enhancement"]["presets"]
  >(() => api.cachedDefaults()?.options.enhancement.presets ?? []);
  const [maxSlotItems, setMaxSlotItems] = useState(
    () => cachedCatalog?.max_slot_items ?? 1,
  );
  const [outputSide, setOutputSide] = useState<Required<NumericRange> | null>(
    () => cachedCatalog?.output_side ?? null,
  );
  const [categories, setCategories] = useState<WorkflowTemplatesResponse["categories"]>(
    () => cachedCatalog?.categories ?? [],
  );
  const [limits, setLimits] = useState(() => api.cachedDefaults()?.options.limits ?? null);
  const [recentReferences, setRecentReferences] = useState<IdentityReference[]>(
    () => cachedRefs?.references ?? [],
  );
  const [stagedImageIds, setStagedImageIds] = useState<string[]>([]);
  const [catalogLoading, setCatalogLoading] = useState(() => cachedCatalog === undefined);
  // Kept raw so its message follows the current language.
  const [catalogError, setCatalogError] = useState<unknown>(null);

  const {
    records: runs, loading: runsLoading, selectedId: selectedRunId, select: selectRun, active: activeRun,
    detailLoading, show: showRun, refresh: refreshRuns, upsert: upsertRun, remove: removeRun,
  } = useSelectedRecords<WorkflowRun>({
    list: loadRunList,
    detail: loadRunRecord,
    storageKey: WORKFLOW_RUN_STORAGE_KEY,
    autoSelect: true,
    listKey: queryKeys.workflows.runs(30),
    detailKey: queryKeys.workflows.run,
  });

  useEffect(() => {
    onSelectedRunChange?.(tab === "runs" ? selectedRunId : null);
  }, [onSelectedRunChange, selectedRunId, tab]);

  const [editorState, setEditorState] = useState<{
    open: boolean;
    mode: "create" | "edit" | "duplicate" | "import";
    template: WorkflowTemplate | null;
    draft: WorkflowTemplateDraft | null;
  }>({ open: false, mode: "create", template: null, draft: null });
  const [editorSaving, setEditorSaving] = useState(false);
  const [editorError, setEditorError] = useState<string | null>(null);

  const [reusePayload, setReusePayload] = useState<WizardReusePayload | null>(null);

  const loadCatalog = useCallback(async (signal?: AbortSignal) => {
    const queryClient = getActiveQueryClient();
    if (!queryClient.getQueryData(queryKeys.workflows.templates())) {
      setCatalogLoading(true);
    }
    setCatalogError(null);
    try {
      const [catalog, refs, defaults] = await Promise.all([
        api.workflowTemplates(signal),
        api.identityReferences(signal).catch(() => ({ references: [] })),
        // Without the defaults the wizard shows toggle ids and no edit sizes.
        api.currentDefaults(signal).catch(() => null),
      ]);
      if (signal?.aborted) return;
      queryClient.setQueryData(queryKeys.workflows.templates(), catalog);
      queryClient.setQueryData(queryKeys.references.identity(), refs);
      setTemplates(catalog.templates);
      setMaxSlotItems(catalog.max_slot_items);
      setOutputSide(catalog.output_side);
      setCategories(catalog.categories);
      if (defaults) {
        setModelBackends(defaults.options.model_backends);
        setSizes(defaults.options.sizes);
        setEnhancementPresets(defaults.options.enhancement.presets);
        setLimits(defaults.options.limits);
      }
      setRecentReferences(refs.references);
    } catch (error) {
      if (signal?.aborted) return;
      setCatalogError(error);
    } finally {
      if (!signal?.aborted) setCatalogLoading(false);
    }
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    void loadCatalog(controller.signal);
    return () => controller.abort();
  }, [loadCatalog]);

  useEffect(() => {
    if (!focus) return;
    selectRun(focus.runId);
    setTab("runs");
    onFocusHandled(focus.token);
  }, [focus, onFocusHandled, selectRun]);

  useEffect(() => {
    if (!stagedImages) return;
    setStagedImageIds(stagedImages.imageIds);
    setTab("wizard");
    onStagedImagesHandled?.(stagedImages.token);
  }, [stagedImages, onStagedImagesHandled]);

  // Refresh runs on job events, polling gently while any run is active.
  const hasActiveRun =
    runs.some((run) => isActiveRunStatus(run.status)) ||
    (activeRun ? isActiveRunStatus(activeRun.status) : false);

  useJobRefresh(
    (source) => refreshRuns(source === "event" ? changedRunId : null),
    { jobsVersion, active: hasActiveRun, intervalMs: 4_000, live: streamLive },
  );

  const notifyToast = useCallback(
    (
      tone: "success" | "error" | "info",
      title: string,
      description?: string,
    ) => {
      onNotify({ tone, title, ...(description ? { description } : {}) });
    },
    [onNotify],
  );

  const handleRunCreated = (run: WorkflowRun) => {
    upsertRun(run, { first: true });
    selectRun(run.id);
    showRun(run);
    setTab("runs");
  };

  const handleSaveTemplate = async (
    draft: WorkflowTemplateDraft,
    editingId: string | null,
  ) => {
    setEditorSaving(true);
    setEditorError(null);
    try {
      if (editingId) {
        await api.updateWorkflowTemplate(editingId, draft);
        notifyToast("success", t("Template updated"), draft.name);
      } else {
        await api.createWorkflowTemplate(draft);
        notifyToast("success", t("Template saved"), draft.name);
      }
      setEditorState({ open: false, mode: "create", template: null, draft: null });
      await loadCatalog();
    } catch (error) {
      setEditorError(errorMessage(error, locale));
    } finally {
      setEditorSaving(false);
    }
  };

  const handleDeleteTemplate = async (template: WorkflowTemplate) => {
    try {
      await api.deleteWorkflowTemplate(template.id);
      notifyToast("info", t("Template deleted"), template.name);
      await loadCatalog();
    } catch (error) {
      notifyToast(
        "error",
        t("Could not delete template"),
        errorMessage(error, locale),
      );
    }
  };

  /** Run ``action`` on a run, show the run it returns and toast the outcome. */
  const runAction = async <R extends { run: WorkflowRun }>(
    action: () => Promise<R>,
    success: (response: R) => [tone: "success" | "info", title: string, description?: string],
    failure: string,
  ) => {
    try {
      const response = await action();
      upsertRun(response.run);
      notifyToast(...success(response));
    } catch (error) {
      notifyToast("error", failure, errorMessage(error, locale));
    }
  };

  const handleRetryItem = (runId: string, index: number, prompt?: string) =>
    runAction(
      () => api.retryWorkflowRunItem(runId, index, prompt !== undefined ? { prompt } : {}),
      () => ["info", t("Shot requeued")],
      t("Retry failed"),
    );

  const handleRetryFailed = (runId: string) =>
    runAction(
      () => api.retryFailedWorkflowRun(runId),
      (response) => [
        "info",
        t("Failed shots requeued"),
        t("{count} shot(s) queued", { count: response.retried_indices.length }),
      ],
      t("Retry failed"),
    );

  const handlePromoteItems = (runId: string, itemIndices?: number[], preset?: string) =>
    runAction(
      () =>
        api.promoteWorkflowRun(runId, {
          ...(itemIndices && itemIndices.length > 0 ? { item_indices: itemIndices } : {}),
          ...(preset && preset !== "default" ? { enhancement: { preset } } : {}),
        }),
      (response) => [
        "success",
        t("4K finish queued"),
        t("{count} shot(s) queued for 4K", { count: response.promoted_job_ids.length }),
      ],
      t("Could not promote draft"),
    );

  const handleCancelRun = (runId: string) =>
    runAction(
      () => api.cancelWorkflowRun(runId),
      (response) => [
        "info",
        t("Queued shots cancelled"),
        t("{count} cancelled", { count: response.cancelled_job_ids.length }),
      ],
      t("Could not cancel run"),
    );

  const handleDeleteRun = async (runId: string) => {
    try {
      await api.deleteWorkflowRun(runId);
      removeRun(runId);
      notifyToast("info", t("Run deleted"));
    } catch (error) {
      notifyToast(
        "error",
        t("Could not delete run"),
        errorMessage(error, locale),
      );
    }
  };

  const handleSaveTemplatePreview = async (
    run: WorkflowRun,
    itemIndices?: number[],
  ) => {
    const template = templates.find((item) => item.id === run.template_id);
    if (!template || template.builtin) return;
    const pickedSet =
      itemIndices && itemIndices.length > 0 ? new Set(itemIndices) : null;
    const candidates = (run.items ?? []).filter(
      (item) =>
        item.state === "succeeded" &&
        item.outputs.length > 0 &&
        (!pickedSet || pickedSet.has(item.index)),
    );
    const chosen: Array<{ imageId: string; label: string }> = [];
    for (const item of candidates) {
      const promoted =
        item.promoted_jobs && item.promoted_jobs.length > 0
          ? item.promoted_jobs[item.promoted_jobs.length - 1]
          : null;
      const output =
        promoted?.state === "succeeded" && promoted.outputs[0]
          ? promoted.outputs[0]
          : item.outputs[0];
      if (output?.image?.id) {
        chosen.push({ imageId: output.image.id, label: item.label || `#${item.index + 1}` });
      }
      if (chosen.length >= 8) break;
    }
    if (chosen.length === 0) return;
    const primarySlot =
      template.slots.find((slot) => !slot.mask && (run.slots[slot.key]?.length ?? 0) > 0) ??
      template.slots.find((slot) => (run.slots[slot.key]?.length ?? 0) > 0);
    const primaryRefId =
      (primarySlot ? run.slots[primarySlot.key]?.[0] : undefined) ??
      Object.values(run.slots).find((ids) => ids.length > 0)?.[0];
    try {
      const payload =
        chosen.length >= 2
          ? {
              kind: "multi_shot" as const,
              image_ids: chosen.map((item) => item.imageId),
              labels: chosen.map((item) => item.label),
              ...(primaryRefId ? { input_reference_id: primaryRefId } : {}),
            }
          : primaryRefId
            ? {
                kind: "before_after" as const,
                before_reference_id: primaryRefId,
                after_image_id: chosen[0].imageId,
              }
            : {
                kind: "single" as const,
                after_image_id: chosen[0].imageId,
              };
      const response = await api.saveWorkflowTemplatePreview(template.id, payload);
      setTemplates((prev) =>
        prev.map((item) =>
          item.id === response.template.id ? response.template : item,
        ),
      );
      notifyToast("success", t("Template preview saved"), template.name);
    } catch (error) {
      notifyToast(
        "error",
        t("Could not save template preview"),
        errorMessage(error, locale),
      );
    }
  };

  const handleReuseRun = (run: WorkflowRun) => {
    setReusePayload({
      templateId: run.template_id,
      name: run.name,
      model: run.model,
      slots: run.slots,
      ...(run.variables ? { variables: run.variables } : {}),
      settings: run.settings,
      token: Date.now(),
    });
    setTab("wizard");
  };

  const handleChainRun = async (
    run: WorkflowRun,
    targetTemplate: WorkflowTemplate,
    itemIndices?: number[],
  ) => {
    const primarySlot =
      targetTemplate.slots.find((slot) => !slot.mask && slot.multiple && slot.required) ??
      targetTemplate.slots.find((slot) => !slot.mask && slot.required) ??
      targetTemplate.slots.find((slot) => !slot.mask) ??
      targetTemplate.slots[0];
    if (!primarySlot) return;
    const uploadKind = uploadKindForSlot(
      primarySlot,
      declaredReferenceMode(modelBackends, targetTemplate.required_reference_mode),
    );
    const kind = uploadKind === "identity" ? "identity" : "source";
    try {
      const exported = await api.exportWorkflowRunReferences(run.id, {
        kind,
        ...(itemIndices && itemIndices.length > 0
          ? { item_indices: itemIndices }
          : {}),
      });
      if (exported.references.length === 0) {
        notifyToast(
          "error",
          t("Could not chain outputs"),
          t("No completed outputs available to chain."),
        );
        return;
      }
      setRecentReferences((prev) => {
        const merged = new Map<string, IdentityReference>();
        for (const item of exported.references) {
          merged.set(item.id, item);
        }
        for (const existing of prev) {
          if (!merged.has(existing.id)) merged.set(existing.id, existing);
        }
        return Array.from(merged.values());
      });
      const exportedIds = exported.references.map((item) => item.id);
      const boundIds = primarySlot.multiple
        ? exportedIds.slice(0, primarySlot.max_items)
        : exportedIds.slice(0, 1);
      const displayTarget = templateTitle(targetTemplate, locale);
      setReusePayload({
        templateId: targetTemplate.id,
        name: `${run.name} → ${displayTarget}`.slice(0, 80),
        slots: { [primarySlot.key]: boundIds },
        token: Date.now(),
      });
      setTab("wizard");
      notifyToast(
        "success",
        t("Outputs chained"),
        t("Loaded {count} image(s) into {template}.", {
          count: boundIds.length,
          template: displayTarget,
        }),
      );
    } catch (error) {
      notifyToast(
        "error",
        t("Could not chain outputs"),
        errorMessage(error, locale),
      );
    }
  };

  const activeRunCount = runs.filter((run) =>
    isActiveRunStatus(run.status),
  ).length;

  return (
    <div className="workflows-view">
      <h1 className="sr-only">{t("Workflows")}</h1>
      <header className="surface-row surface-row--between surface-row--wrap workflows-view__header">
          <div
            className="segmented workflows-view__tabs"
            role="tablist"
            aria-label={t("Workflows workspace")}
          >
            <button
              type="button"
              role="tab"
              aria-selected={tab === "wizard"}
              className={`segmented__option workflow-tab ${tab === "wizard" ? "is-active" : ""}`}
              onClick={() => setTab("wizard")}
            >
              <Wand2 size={15} aria-hidden="true" />
              <span>{t("Templates wizard")}</span>
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={tab === "runs"}
              className={`segmented__option workflow-tab ${tab === "runs" ? "is-active" : ""}`}
              onClick={() => setTab("runs")}
            >
              <Layers size={15} aria-hidden="true" />
              <span>{t("Batch runs")}</span>
              {runs.length > 0 && (
                <span
                  className={`badge badge--mono workflow-tab__count ${activeRunCount > 0 ? "badge--accent is-live" : "badge--neutral"}`}
                >
                  {activeRunCount > 0 ? activeRunCount : runs.length}
                </span>
              )}
            </button>
          </div>
          <Tooltip
            label={t(
              "Guided photo editing templates and batch runs that reuse reference photos across multiple shots.",
            )}
            placement="bottom"
          >
            <button
              type="button"
              className="field__info workflows-view__info"
              aria-label={t("About Workflows")}
            >
              <Info size={14} aria-hidden="true" />
            </button>
          </Tooltip>
      </header>

      {catalogError !== null && tab === "wizard" && (
        <Notice tone="danger" compact role="alert">
          {errorMessage(catalogError, locale)}
        </Notice>
      )}

      {tab === "wizard" ? (
        catalogLoading && templates.length === 0 ? (
          <EmptyState as="div" compact description={t("Loading workflow templates…")} />
        ) : (
          <WorkflowWizard
            templates={templates}
            modelBackends={modelBackends}
            sizes={sizes}
            enhancementPresets={enhancementPresets}
            outputSide={outputSide}
            categories={categories}
            toggleLabels={limits?.toggle_labels ?? {}}
            editResolution={limits?.edit_resolution ?? null}
            recentReferences={recentReferences}
            stagedImageIds={stagedImageIds}
            onClearStagedImages={() => setStagedImageIds([])}
            reusePayload={reusePayload}
            onReuseHandled={(token) =>
              setReusePayload((cur) => (cur?.token === token ? null : cur))
            }
            onReferenceUploaded={(ref) =>
              setRecentReferences((prev) => [
                ref,
                ...prev.filter((item) => item.id !== ref.id),
              ])
            }
            onCreateTemplate={() => {
              setEditorError(null);
              setEditorState({
                open: true,
                mode: "create",
                template: null,
                draft: null,
              });
            }}
            onImportTemplate={(draft) => {
              setEditorError(null);
              setEditorState({
                open: true,
                mode: "import",
                template: null,
                draft,
              });
            }}
            onEditTemplate={(template) => {
              setEditorError(null);
              setEditorState({
                open: true,
                mode: "edit",
                template,
                draft: null,
              });
            }}
            onDuplicateTemplate={(template) => {
              setEditorError(null);
              setEditorState({
                open: true,
                mode: "duplicate",
                template,
                draft: null,
              });
            }}
            onDeleteTemplate={handleDeleteTemplate}
            onRunCreated={handleRunCreated}
            onNotify={notifyToast}
          />
        )
      ) : (
        <WorkflowRunMonitor
          runs={runs}
          templates={templates}
          selectedRunId={selectedRunId}
          activeRun={activeRun}
          loadingRuns={runsLoading}
          loadingDetail={detailLoading}
          modelBackends={modelBackends}
          enhancementPresets={enhancementPresets}
          onSelectRun={selectRun}
          onRefresh={refreshRuns}
          onRetryItem={handleRetryItem}
          onRetryFailed={handleRetryFailed}
          onPromoteItems={handlePromoteItems}
          onCancelRun={handleCancelRun}
          onDeleteRun={handleDeleteRun}
          onReuseRun={handleReuseRun}
          onChainRun={handleChainRun}
          onSaveTemplatePreview={handleSaveTemplatePreview}
          onOpenGallery={onOpenGallery}
          onOpenChatEdit={onOpenChatEdit}
          onNotify={notifyToast}
        />
      )}

      <TemplateEditorModal
        open={editorState.open}
        mode={editorState.mode}
        initialTemplate={editorState.template}
        initialDraft={editorState.draft}
        modelBackends={modelBackends}
        maxSlotItems={maxSlotItems}
        outputSide={outputSide}
        categories={categories}
        saving={editorSaving}
        error={editorError}
        onClose={() =>
          setEditorState({
            open: false,
            mode: "create",
            template: null,
            draft: null,
          })
        }
        onSave={handleSaveTemplate}
      />
    </div>
  );
}
