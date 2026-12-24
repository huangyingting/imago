import { Layers, Wand2 } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";

import { TemplateEditorModal } from "../features/workflows/components/TemplateEditorModal";
import { WorkflowRunMonitor } from "../features/workflows/components/WorkflowRunMonitor";
import {
  WorkflowWizard,
  type WizardReusePayload,
} from "../features/workflows/components/WorkflowWizard";
import {
  isActiveRunStatus,
  readStoredWorkflowRunId,
  templateTitle,
  declaredReferenceMode,
  uploadKindForSlot,
  writeStoredWorkflowRunId,
} from "../features/workflows/domain";
import { useI18n } from "../i18n";
import type { NotificationInput } from "../hooks/useNotifications";
import { api, errorMessage } from "../lib/api";
import type {
  ComposerOptions,
  IdentityReference,
  ModelBackend,
  NumericRange,
  SizePresetOption,
  WorkflowRun,
  WorkflowTemplate,
  WorkflowTemplateDraft,
  WorkflowTemplatesResponse,
} from "../types/api";

export interface WorkflowFocus {
  runId: string;
  token: number;
}

export interface WorkflowStagedImages {
  imageIds: string[];
  token: number;
}

interface WorkflowsViewProps {
  jobsVersion: number;
  focus: WorkflowFocus | null;
  onFocusHandled: (token: number) => void;
  stagedImages?: WorkflowStagedImages | null;
  onStagedImagesHandled?: (token: number) => void;
  onOpenGallery: (outputPath: string) => void;
  onOpenChatEdit?: (imageId: string) => void;
  onNotify: (input: NotificationInput) => void;
}

type WorkflowsTab = "wizard" | "runs";

export function WorkflowsView({
  jobsVersion,
  focus,
  onFocusHandled,
  stagedImages = null,
  onStagedImagesHandled,
  onOpenGallery,
  onOpenChatEdit,
  onNotify,
}: WorkflowsViewProps) {
  const { locale, t } = useI18n();
  const [tab, setTab] = useState<WorkflowsTab>("wizard");
  const [templates, setTemplates] = useState<WorkflowTemplate[]>([]);
  const [modelBackends, setModelBackends] = useState<Record<string, ModelBackend>>({});
  const [sizes, setSizes] = useState<SizePresetOption[]>([]);
  const [enhancementPresets, setEnhancementPresets] = useState<
    ComposerOptions["enhancement"]["presets"]
  >([]);
  const [maxSlotItems, setMaxSlotItems] = useState(1);
  const [outputSide, setOutputSide] = useState<Required<NumericRange> | null>(null);
  const [categories, setCategories] = useState<WorkflowTemplatesResponse["categories"]>([]);
  const [toggleLabels, setToggleLabels] = useState<Record<string, string>>({});
  const [recentReferences, setRecentReferences] = useState<IdentityReference[]>([]);
  const [stagedImageIds, setStagedImageIds] = useState<string[]>([]);
  const [catalogLoading, setCatalogLoading] = useState(true);
  const [catalogError, setCatalogError] = useState<string | null>(null);

  const [runs, setRuns] = useState<WorkflowRun[]>([]);
  const [runsLoading, setRunsLoading] = useState(true);
  const [selectedRunId, setSelectedRunId] = useState<string | null>(() =>
    readStoredWorkflowRunId(),
  );
  const [activeRun, setActiveRun] = useState<WorkflowRun | null>(null);
  const [detailLoading, setDetailLoading] = useState(false);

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
    setCatalogLoading(true);
    setCatalogError(null);
    try {
      const [catalog, refs] = await Promise.all([
        api.workflowTemplates(signal),
        api.identityReferences(signal).catch(() => ({ references: [] })),
      ]);
      if (signal?.aborted) return;
      setTemplates(catalog.templates);
      setModelBackends(catalog.model_backends);
      setSizes(catalog.sizes);
      setEnhancementPresets(catalog.enhancement_presets ?? []);
      setMaxSlotItems(catalog.max_slot_items);
      setOutputSide(catalog.output_side);
      setCategories(catalog.categories);
      setToggleLabels(catalog.toggle_labels);
      setRecentReferences(refs.references);
    } catch (error) {
      if (signal?.aborted) return;
      setCatalogError(errorMessage(error, locale));
    } finally {
      if (!signal?.aborted) setCatalogLoading(false);
    }
  }, []);

  const loadRuns = useCallback(async (signal?: AbortSignal) => {
    setRunsLoading(true);
    try {
      const response = await api.workflowRuns(30, signal);
      if (signal?.aborted) return;
      setRuns(response.runs);
      setSelectedRunId((current) => {
        if (current && response.runs.some((run) => run.id === current)) {
          return current;
        }
        const first = response.runs[0]?.id ?? null;
        writeStoredWorkflowRunId(first);
        return first;
      });
    } catch {
      // Keep previous list on transient polling errors.
    } finally {
      if (!signal?.aborted) setRunsLoading(false);
    }
  }, []);

  // Numbers detail requests: only the latest one's reply is shown, so a slow
  // poll for a previously selected run never replaces the current one.
  const detailRequest = useRef(0);
  const showRun = useCallback((run: WorkflowRun | null) => {
    detailRequest.current += 1;
    setActiveRun(run);
  }, []);
  const loadRunDetail = useCallback(async (runId: string, signal?: AbortSignal) => {
    const request = ++detailRequest.current;
    setDetailLoading(true);
    try {
      const response = await api.workflowRun(runId, signal);
      if (signal?.aborted || request !== detailRequest.current) return;
      setActiveRun(response.run);
    } catch {
      // A failed refresh keeps the run on screen; only a failed first load clears it.
      if (!signal?.aborted && request === detailRequest.current) {
        setActiveRun((current) => (current?.id === runId ? current : null));
      }
    } finally {
      if (!signal?.aborted && request === detailRequest.current) setDetailLoading(false);
    }
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    void loadCatalog(controller.signal);
    void loadRuns(controller.signal);
    return () => controller.abort();
  }, [loadCatalog, loadRuns]);

  useEffect(() => {
    if (!focus) return;
    setSelectedRunId(focus.runId);
    writeStoredWorkflowRunId(focus.runId);
    setTab("runs");
    onFocusHandled(focus.token);
  }, [focus, onFocusHandled]);

  useEffect(() => {
    if (!stagedImages) return;
    setStagedImageIds(stagedImages.imageIds);
    setTab("wizard");
    onStagedImagesHandled?.(stagedImages.token);
  }, [stagedImages, onStagedImagesHandled]);

  useEffect(() => {
    if (!selectedRunId) {
      showRun(null);
      return;
    }
    const controller = new AbortController();
    void loadRunDetail(selectedRunId, controller.signal);
    return () => controller.abort();
  }, [selectedRunId, loadRunDetail]);

  // Refresh runs whenever job status events arrive over SSE.
  useEffect(() => {
    if (jobsVersion === 0) return;
    void loadRuns();
    if (selectedRunId) {
      void loadRunDetail(selectedRunId);
    }
  }, [jobsVersion, selectedRunId, loadRuns, loadRunDetail]);

  // Poll gently while any run is active as a safety net alongside SSE.
  const hasActiveRun =
    runs.some((run) => isActiveRunStatus(run.status)) ||
    (activeRun ? isActiveRunStatus(activeRun.status) : false);

  useEffect(() => {
    if (!hasActiveRun) return;
    const timer = window.setInterval(() => {
      void loadRuns();
      if (selectedRunId) {
        void loadRunDetail(selectedRunId);
      }
    }, 4_000);
    return () => window.clearInterval(timer);
  }, [hasActiveRun, selectedRunId, loadRuns, loadRunDetail]);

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

  const handleSelectRun = (runId: string) => {
    setSelectedRunId(runId);
    writeStoredWorkflowRunId(runId);
  };

  const handleRunCreated = (run: WorkflowRun) => {
    setRuns((prev) => [run, ...prev.filter((item) => item.id !== run.id)]);
    setSelectedRunId(run.id);
    showRun(run);
    writeStoredWorkflowRunId(run.id);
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

  const handleRetryItem = async (
    runId: string,
    index: number,
    prompt?: string,
  ) => {
    try {
      const response = await api.retryWorkflowRunItem(
        runId,
        index,
        prompt !== undefined ? { prompt } : {},
      );
      showRun(response.run);
      setRuns((prev) =>
        prev.map((item) => (item.id === runId ? response.run : item)),
      );
      notifyToast("info", t("Shot requeued"));
    } catch (error) {
      notifyToast(
        "error",
        t("Retry failed"),
        errorMessage(error, locale),
      );
    }
  };

  const handleRetryFailed = async (runId: string) => {
    try {
      const response = await api.retryFailedWorkflowRun(runId);
      showRun(response.run);
      setRuns((prev) =>
        prev.map((item) => (item.id === runId ? response.run : item)),
      );
      notifyToast(
        "info",
        t("Failed shots requeued"),
        t("{count} shot(s) queued", {
          count: response.retried_indices.length,
        }),
      );
    } catch (error) {
      notifyToast(
        "error",
        t("Retry failed"),
        errorMessage(error, locale),
      );
    }
  };

  const handlePromoteItems = async (
    runId: string,
    itemIndices?: number[],
    preset?: string,
  ) => {
    try {
      const response = await api.promoteWorkflowRun(runId, {
        ...(itemIndices && itemIndices.length > 0
          ? { item_indices: itemIndices }
          : {}),
        ...(preset && preset !== "default"
          ? { enhancement: { preset } }
          : {}),
      });
      showRun(response.run);
      setRuns((prev) =>
        prev.map((item) => (item.id === runId ? response.run : item)),
      );
      notifyToast(
        "success",
        t("4K finish queued"),
        t("{count} shot(s) queued for 4K", {
          count: response.promoted_job_ids.length,
        }),
      );
    } catch (error) {
      notifyToast(
        "error",
        t("Could not promote draft"),
        errorMessage(error, locale),
      );
    }
  };

  const handleCancelRun = async (runId: string) => {
    try {
      const response = await api.cancelWorkflowRun(runId);
      showRun(response.run);
      setRuns((prev) =>
        prev.map((item) => (item.id === runId ? response.run : item)),
      );
      notifyToast(
        "info",
        t("Queued shots cancelled"),
        t("{count} cancelled", { count: response.cancelled_job_ids.length }),
      );
    } catch (error) {
      notifyToast(
        "error",
        t("Could not cancel run"),
        errorMessage(error, locale),
      );
    }
  };

  const handleDeleteRun = async (runId: string) => {
    try {
      await api.deleteWorkflowRun(runId);
      setRuns((prev) => {
        const next = prev.filter((item) => item.id !== runId);
        if (selectedRunId === runId) {
          const fallback = next[0]?.id ?? null;
          setSelectedRunId(fallback);
          writeStoredWorkflowRunId(fallback);
        }
        return next;
      });
      notifyToast("info", t("Run deleted"));
    } catch (error) {
      notifyToast(
        "error",
        t("Could not delete run"),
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
      <header className="workflows-view__header">
        <div>
          <h1 className="workflows-view__title">{t("Workflows")}</h1>
          <p className="workflows-view__sub">
            {t(
              "Guided photo editing templates and batch runs that reuse reference photos across multiple shots.",
            )}
          </p>
        </div>

        <div
          className="workflows-view__tabs"
          role="tablist"
          aria-label={t("Workflows workspace")}
        >
          <button
            type="button"
            role="tab"
            aria-selected={tab === "wizard"}
            className={`workflow-tab ${tab === "wizard" ? "is-active" : ""}`}
            onClick={() => setTab("wizard")}
          >
            <Wand2 size={15} aria-hidden="true" />
            <span>{t("Templates wizard")}</span>
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={tab === "runs"}
            className={`workflow-tab ${tab === "runs" ? "is-active" : ""}`}
            onClick={() => setTab("runs")}
          >
            <Layers size={15} aria-hidden="true" />
            <span>{t("Batch runs")}</span>
            {runs.length > 0 && (
              <span
                className={`workflow-tab__count ${activeRunCount > 0 ? "is-live" : ""}`}
              >
                {activeRunCount > 0 ? activeRunCount : runs.length}
              </span>
            )}
          </button>
        </div>
      </header>

      {catalogError && tab === "wizard" && (
        <p className="workflow-inline-error" role="alert">
          {catalogError}
        </p>
      )}

      {tab === "wizard" ? (
        catalogLoading && templates.length === 0 ? (
          <div className="workflow-empty">
            <p>{t("Loading workflow templates…")}</p>
          </div>
        ) : (
          <WorkflowWizard
            templates={templates}
            modelBackends={modelBackends}
            sizes={sizes}
            enhancementPresets={enhancementPresets}
            outputSide={outputSide}
            categories={categories}
            toggleLabels={toggleLabels}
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
          onSelectRun={handleSelectRun}
          onRefresh={() => {
            void loadRuns();
            if (selectedRunId) void loadRunDetail(selectedRunId);
          }}
          onRetryItem={handleRetryItem}
          onRetryFailed={handleRetryFailed}
          onPromoteItems={handlePromoteItems}
          onCancelRun={handleCancelRun}
          onDeleteRun={handleDeleteRun}
          onReuseRun={handleReuseRun}
          onChainRun={handleChainRun}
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
