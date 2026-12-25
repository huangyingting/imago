import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import { useI18n } from "../../../i18n";
import { api, errorMessage, exactSeed } from "../../../lib/api";
import { STORAGE_KEYS } from "../../../lib/storageKeys";
import type {
  IdentityReference,
  ImageQualityReport,
  WorkflowRunPreview,
  WorkflowRunSettings,
  WorkflowRunSubmission,
  WorkflowTemplate,
  WorkflowTemplateCategory,
  WorkflowTemplateShot,
  WorkflowTemplateSlot,
} from "../../../types/api";
import {
  defaultVariableValues,
  estimateItemCount,
  parseImportedTemplateJson,
  primaryPhotoSlot,
  parsePromptFileLines,
  declaredReferenceMode,
  referenceModeForTemplate,
  type RunSettingsDraft,
  runSettingsDraft,
  slotLabel,
  slotValidationIssues,
  templateDescription,
  templateTitle,
  templateToExportJson,
  uploadKindForSlot,
} from "../domain";
import { TemplateCard } from "./TemplateCard";

import type { WorkflowWizardProps } from "./WorkflowWizard";
import { asImageBlob } from "../../../lib/images";
import { downloadBlob } from "../../../lib/download";
import { readStored, writeStored } from "../../../lib/storage";

export type WizardStep = 1 | 2 | 3;

const FAVORITE_TEMPLATES_KEY = STORAGE_KEYS.favoriteTemplates;

function readFavoriteTemplates(): string[] {
  const raw = readStored(FAVORITE_TEMPLATES_KEY);
  if (!raw) return [];
  try {
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed)
      ? parsed.filter((item): item is string => typeof item === "string")
      : [];
  } catch {
    return [];
  }
}

/** The workflow wizard's state and actions, shared by its steps. */
export function useWorkflowWizard({
  templates,
  modelBackends,
  sizes,
  enhancementPresets = [],
  outputSide,
  categories,
  toggleLabels,
  editResolution,
  recentReferences,
  stagedImageIds = [],
  onClearStagedImages,
  reusePayload,
  onReuseHandled,
  onReferenceUploaded,
  onCreateTemplate,
  onImportTemplate,
  onEditTemplate,
  onDuplicateTemplate,
  onDeleteTemplate,
  onRunCreated,
  onNotify,
}: WorkflowWizardProps) {
  const { locale, t } = useI18n();
  const [step, setStep] = useState<WizardStep>(1);
  const [categoryFilter, setCategoryFilter] = useState<
    "all" | "favorites" | WorkflowTemplateCategory
  >("all");
  const [favoriteIds, setFavoriteIds] = useState<string[]>(() =>
    readFavoriteTemplates(),
  );
  const favoriteSet = useMemo(() => new Set(favoriteIds), [favoriteIds]);
  const favoriteCount = useMemo(
    () => templates.filter((item) => favoriteSet.has(item.id)).length,
    [templates, favoriteSet],
  );
  const toggleFavorite = useCallback((templateId: string) => {
    setFavoriteIds((prev) => {
      const next = prev.includes(templateId)
        ? prev.filter((id) => id !== templateId)
        : [templateId, ...prev];
      writeStored(FAVORITE_TEMPLATES_KEY, JSON.stringify(next));
      return next;
    });
  }, []);
  const [searchQuery, setSearchQuery] = useState("");
  const [selectedTemplateId, setSelectedTemplateId] = useState<string | null>(
    null,
  );
  const [slotBindings, setSlotBindings] = useState<Record<string, string[]>>(
    {},
  );
  const [uploadedQualityById, setUploadedQualityById] = useState<
    Record<string, ImageQualityReport>
  >({});
  const recordReferenceQuality = useCallback((refs: IdentityReference[]) => {
    setUploadedQualityById((prev) => {
      let changed = false;
      const next = { ...prev };
      for (const ref of refs) {
        if (ref.quality) {
          next[ref.id] = ref.quality;
          changed = true;
        }
      }
      return changed ? next : prev;
    });
  }, []);
  const referenceQualityById = useMemo(() => {
    const merged: Record<string, ImageQualityReport> = {};
    for (const ref of recentReferences) {
      if (ref.quality) merged[ref.id] = ref.quality;
    }
    return { ...merged, ...uploadedQualityById };
  }, [recentReferences, uploadedQualityById]);
  const [variableValues, setVariableValues] = useState<Record<string, string>>(
    {},
  );
  const [uploadingSlot, setUploadingSlot] = useState<string | null>(null);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [pickerSlot, setPickerSlot] = useState<string | null>(null);
  const [galleryPickerSlot, setGalleryPickerSlot] =
    useState<WorkflowTemplateSlot | null>(null);
  const [maskPainterSlot, setMaskPainterSlot] =
    useState<WorkflowTemplateSlot | null>(null);
  const [importingStaged, setImportingStaged] = useState(false);
  const [promptText, setPromptText] = useState("");
  const [perImagePrompt, setPerImagePrompt] = useState("");
  const [shots, setShots] = useState<WorkflowTemplateShot[]>([]);
  const [runName, setRunName] = useState("");
  const [selectedModel, setSelectedModel] = useState("");
  const [run, setRun] = useState<RunSettingsDraft>(() => runSettingsDraft());
  const updateRun = useCallback(
    <K extends keyof RunSettingsDraft>(key: K, value: RunSettingsDraft[K]) =>
      setRun((current) => ({ ...current, [key]: value })),
    [],
  );
  const [preview, setPreview] = useState<WorkflowRunPreview | null>(null);
  const [previewLoading, setPreviewLoading] = useState(false);
  const [previewError, setPreviewError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [submitError, setSubmitError] = useState<string | null>(null);
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null);
  const promptTextareaRef = useRef<HTMLTextAreaElement | null>(null);

  const selectedTemplate = useMemo(
    () => templates.find((item) => item.id === selectedTemplateId) ?? null,
    [templates, selectedTemplateId],
  );

  const selectedBackend = selectedModel ? modelBackends[selectedModel] : undefined;
  const activeRefMode = useMemo(
    () => referenceModeForTemplate(selectedTemplate, selectedBackend),
    [selectedTemplate, selectedBackend],
  );

  const initializeTemplateState = useCallback(
    (
      template: WorkflowTemplate,
      overrides?: {
        name?: string;
        model?: string;
        slots?: Record<string, string[]>;
        variables?: Record<string, string>;
        settings?: WorkflowRunSettings;
      },
    ) => {
      const defaults = template.defaults ?? {};
      const nextModel =
        (overrides?.model && template.eligible_models.includes(overrides.model)
          ? overrides.model
          : template.recommended_model ?? template.eligible_models[0]) ?? "";
      setSelectedTemplateId(template.id);
      setSlotBindings(
        overrides?.slots
          ? Object.fromEntries(
              Object.entries(overrides.slots).map(([key, ids]) => [key, [...ids]]),
            )
          : {},
      );
      setVariableValues(defaultVariableValues(template, overrides?.variables));
      setPromptText("");
      setPerImagePrompt(template.default_prompt ?? "");
      setShots(template.shots.map((shot) => ({ ...shot })));
      setRunName(overrides?.name ?? templateTitle(template, locale));
      setSelectedModel(nextModel);
      setRun(runSettingsDraft(defaults, overrides?.settings));
      setUploadError(null);
      setPreviewError(null);
      setSubmitError(null);
      setPreview(null);
      setPickerSlot(null);
      setGalleryPickerSlot(null);
      setMaskPainterSlot(null);
    },
    [locale],
  );

  useEffect(() => {
    if (!reusePayload) return;
    const template = templates.find((item) => item.id === reusePayload.templateId);
    if (template) {
      initializeTemplateState(template, {
        name: reusePayload.name,
        model: reusePayload.model,
        slots: reusePayload.slots,
        variables: reusePayload.variables,
        settings: reusePayload.settings,
      });
      setStep(2);
    }
    onReuseHandled(reusePayload.token);
  }, [reusePayload, templates, initializeTemplateState, onReuseHandled]);

  useEffect(() => {
    if (stagedImageIds.length > 0) {
      setStep(1);
    }
  }, [stagedImageIds]);

  const handleSelectTemplate = async (template: WorkflowTemplate) => {
    if (stagedImageIds.length > 0) {
      const primarySlot = primaryPhotoSlot(template);
      if (primarySlot) {
        const uploadKind = uploadKindForSlot(
          primarySlot,
          declaredReferenceMode(modelBackends, template.required_reference_mode),
        );
        const idsToImport = primarySlot.multiple
          ? stagedImageIds.slice(0, primarySlot.max_items)
          : stagedImageIds.slice(0, 1);
        setImportingStaged(true);
        try {
          const response = await api.importCatalogImagesAsReferences({
            image_ids: idsToImport,
            kind: uploadKind,
          });
          for (const ref of response.references) {
            onReferenceUploaded(ref);
          }
          recordReferenceQuality(response.references);
          const boundIds = response.references.map((ref) => ref.id);
          initializeTemplateState(template, {
            slots: boundIds.length > 0 ? { [primarySlot.key]: boundIds } : {},
          });
          onClearStagedImages?.();
          setStep(2);
          if (boundIds.length > 0) {
            onNotify(
              "success",
              t("Loaded gallery photos"),
              t("Bound {count} image(s) into {slot}.", {
                count: boundIds.length,
                slot: slotLabel(primarySlot, locale),
              }),
            );
          }
          return;
        } catch (error) {
          onNotify(
            "error",
            t("Could not import gallery photos"),
            errorMessage(error, locale),
          );
        } finally {
          setImportingStaged(false);
        }
      }
    }
    initializeTemplateState(template);
    setStep(2);
  };

  const handleExportTemplateJson = (template: WorkflowTemplate) => {
    const json = templateToExportJson(template);
    downloadBlob(new Blob([json], { type: "application/json" }), `${template.id}.json`);
    onNotify("info", t("Exported template JSON"), `${template.id}.json`);
  };

  const handleImportTemplateFile = async (file: File) => {
    try {
      const content = await file.text();
      const draft = parseImportedTemplateJson(content, categories);
      onImportTemplate?.(draft);
    } catch (error) {
      onNotify(
        "error",
        t("Could not import template JSON"),
        errorMessage(error, locale),
      );
    }
  };

  const filteredTemplates = useMemo(() => {
    const query = searchQuery.trim().toLowerCase();
    const matched = templates.filter((item) => {
      if (categoryFilter === "favorites") {
        if (!favoriteSet.has(item.id)) return false;
      } else if (categoryFilter !== "all" && item.category !== categoryFilter) {
        return false;
      }
      if (!query) return true;
      const locName = templateTitle(item, locale).toLowerCase();
      const locDesc = templateDescription(item, locale).toLowerCase();
      return (
        item.name.toLowerCase().includes(query) ||
        item.description.toLowerCase().includes(query) ||
        locName.includes(query) ||
        locDesc.includes(query) ||
        item.category.toLowerCase().includes(query)
      );
    });
    return matched.sort(
      (a, b) => Number(favoriteSet.has(b.id)) - Number(favoriteSet.has(a.id)),
    );
  }, [templates, categoryFilter, searchQuery, locale, favoriteSet]);

  const availableTemplates = useMemo(
    () => filteredTemplates.filter((item) => item.eligible_models.length > 0),
    [filteredTemplates],
  );
  const unavailableTemplates = useMemo(
    () => filteredTemplates.filter((item) => item.eligible_models.length === 0),
    [filteredTemplates],
  );

  const validationIssues = useMemo(() => {
    if (!selectedTemplate) return [];
    return slotValidationIssues(
      selectedTemplate,
      slotBindings,
      promptText,
      perImagePrompt,
      variableValues,
      locale,
    );
  }, [
    selectedTemplate,
    slotBindings,
    promptText,
    perImagePrompt,
    variableValues,
    locale,
  ]);

  const buildSubmission = useCallback((): WorkflowRunSubmission | null => {
    if (!selectedTemplate) return null;
    const parsedWidth = Number.parseInt(run.width, 10);
    const parsedHeight = Number.parseInt(run.height, 10);
    const parsedSteps =
      run.steps.trim() !== "" ? Number.parseInt(run.steps.trim(), 10) : null;
    const parsedRefRes =
      run.referenceResolution.trim() !== ""
        ? Number.parseInt(run.referenceResolution.trim(), 10)
        : null;
    const parsedSeed = exactSeed(run.baseSeed);
    const parsedStrength =
      run.referenceStrength.trim() !== ""
        ? Number.parseFloat(run.referenceStrength.trim())
        : null;
    const backendToggleIds = selectedBackend?.backend_params ?? [];
    const activeToggles: Record<string, boolean> = {};
    for (const key of backendToggleIds) {
      if (typeof run.toggles[key] === "boolean") {
        activeToggles[key] = run.toggles[key];
      }
    }
    const effectiveVariant =
      activeRefMode?.variants && activeRefMode.variants.length > 0
        ? (activeRefMode.variants.includes(run.referenceVariant)
            ? run.referenceVariant
            : activeRefMode.variants[0])
        : undefined;
    const isCutout = Boolean(activeRefMode?.alpha_output);
    const effectiveDraft = isCutout ? false : run.draft;
    const settings: WorkflowRunSettings = {
      use_source_size: run.useSourceSize && Boolean(activeRefMode?.source_canvas),
      ...(!run.useSourceSize || !activeRefMode?.source_canvas
        ? {
            ...(Number.isFinite(parsedWidth) && parsedWidth >= (outputSide?.min ?? 1)
              ? { width: parsedWidth }
              : {}),
            ...(Number.isFinite(parsedHeight) && parsedHeight >= (outputSide?.min ?? 1)
              ? { height: parsedHeight }
              : {}),
          }
        : {}),
      ...(parsedSteps !== null && Number.isFinite(parsedSteps) && parsedSteps >= 1
        ? { steps: parsedSteps }
        : {}),
      ...(activeRefMode?.source_canvas &&
      parsedRefRes !== null &&
      Number.isFinite(parsedRefRes) &&
      parsedRefRes >= 256
        ? { reference_resolution: parsedRefRes }
        : {}),
      ...(effectiveVariant ? { reference_variant: effectiveVariant } : {}),
      ...(activeRefMode?.strength &&
      parsedStrength !== null &&
      Number.isFinite(parsedStrength)
        ? { reference_strength: parsedStrength }
        : {}),
      seed_strategy: run.seedStrategy,
      ...(parsedSeed !== undefined ? { seed: parsedSeed } : {}),
      toggles: activeToggles,
      draft: effectiveDraft,
      ...(!effectiveDraft &&
      run.enhancementPreset &&
      run.enhancementPreset !== "default"
        ? { enhancement_preset: run.enhancementPreset }
        : {}),
      seedvr2: effectiveDraft ? false : run.seedvr2,
      tonal_balance: run.tonalBalance,
    };

    const payload: WorkflowRunSubmission = {
      template_id: selectedTemplate.id,
      name: runName.trim() || selectedTemplate.name,
      ...(selectedModel ? { model: selectedModel } : {}),
      slots: slotBindings,
      ...((selectedTemplate.variables?.length ?? 0) > 0
        ? { variables: variableValues }
        : {}),
      settings,
    };
    if (selectedTemplate.execution_mode === "fanout") {
      payload.shots = shots;
    } else if (selectedTemplate.execution_mode === "per_image") {
      payload.prompt = perImagePrompt;
    } else {
      payload.prompt_text = promptText;
    }
    return payload;
  }, [
    selectedTemplate,
    run,
    selectedBackend,
    activeRefMode,
    runName,
    selectedModel,
    slotBindings,
    variableValues,
    shots,
    perImagePrompt,
    promptText,
  ]);

  useEffect(() => {
    if (step !== 3 || !selectedTemplate || !selectedModel) {
      return;
    }
    const payload = buildSubmission();
    if (!payload) return;
    const controller = new AbortController();
    const timer = window.setTimeout(() => {
      setPreviewLoading(true);
      setPreviewError(null);
      api
        .previewWorkflowRun(payload, controller.signal)
        .then((response) => {
          setPreview(response.preview);
          setPreviewLoading(false);
        })
        .catch((error: unknown) => {
          if (controller.signal.aborted) return;
          setPreview(null);
          setPreviewError(
            errorMessage(error, locale),
          );
          setPreviewLoading(false);
        });
    }, 180);
    return () => {
      window.clearTimeout(timer);
      controller.abort();
    };
  }, [step, selectedTemplate, selectedModel, buildSubmission]);

  const handleUploadFiles = async (
    slot: WorkflowTemplateSlot,
    fileList: FileList | File[],
  ) => {
    if (!selectedTemplate) return;
    const files = [...fileList].filter(Boolean);
    if (files.length === 0) return;
    setUploadError(null);
    setUploadingSlot(slot.key);
    try {
      const existing = slotBindings[slot.key] ?? [];
      const room = slot.multiple
        ? Math.max(0, slot.max_items - existing.length)
        : 1;
      const toUpload = slot.multiple ? files.slice(0, room) : files.slice(0, 1);
      if (toUpload.length === 0) {
        setUploadError(
          t("Slot {label} already has the maximum of {max} photos.", {
            label: slot.label,
            max: slot.max_items,
          }),
        );
        return;
      }
      const uploadKind = uploadKindForSlot(slot, activeRefMode);
      const uploadedIds: string[] = [];
      for (const file of toUpload) {
        const blob = await asImageBlob(file);
        const response =
          uploadKind === "identity"
            ? await api.uploadReferenceImage(blob)
            : await api.uploadEditReference(blob, uploadKind);
        uploadedIds.push(response.reference.id);
        onReferenceUploaded(response.reference);
        recordReferenceQuality([response.reference]);
      }
      setSlotBindings((prev) => ({
        ...prev,
        [slot.key]: slot.multiple
          ? [...(prev[slot.key] ?? []), ...uploadedIds].slice(0, slot.max_items)
          : uploadedIds.slice(0, 1),
      }));
    } catch (error) {
      setUploadError(errorMessage(error, locale));
    } finally {
      setUploadingSlot(null);
    }
  };

  const handleAttachExisting = (slot: WorkflowTemplateSlot, refId: string) => {
    setUploadError(null);
    setSlotBindings((prev) => {
      const current = prev[slot.key] ?? [];
      if (!slot.multiple) {
        return { ...prev, [slot.key]: [refId] };
      }
      if (current.includes(refId) || current.length >= slot.max_items) {
        return prev;
      }
      return { ...prev, [slot.key]: [...current, refId] };
    });
    if (!slot.multiple) {
      setPickerSlot(null);
    }
  };

  const handleRemoveRef = (slotKey: string, index: number) => {
    setSlotBindings((prev) => ({
      ...prev,
      [slotKey]: (prev[slotKey] ?? []).filter((_, i) => i !== index),
    }));
  };

  const handleImportPromptFile = async (file: File) => {
    const content = await file.text();
    setPromptText(content);
  };

  const insertTokenIntoPrompt = (token: string) => {
    const el = promptTextareaRef.current;
    if (!el) {
      setPromptText((prev) => (prev ? `${prev} ${token}` : token));
      return;
    }
    const start = el.selectionStart ?? promptText.length;
    const end = el.selectionEnd ?? promptText.length;
    const next = `${promptText.slice(0, start)}${token}${promptText.slice(end)}`;
    setPromptText(next);
    window.requestAnimationFrame(() => {
      el.focus();
      const caret = start + token.length;
      el.setSelectionRange(caret, caret);
    });
  };

  const handleLaunch = async () => {
    const built = buildSubmission();
    if (!built) return;
    // Without a seed of its own, a run draws a new base seed: submit the
    // preview's so the run renders the seeds the review step showed.
    const previewSeed = exactSeed(preview?.settings.seed);
    const payload =
      built.settings?.seed === undefined && previewSeed !== undefined
        ? { ...built, settings: { ...built.settings, seed: previewSeed } }
        : built;
    setSubmitting(true);
    setSubmitError(null);
    try {
      const response = await api.createWorkflowRun(payload);
      onNotify(
        "success",
        t("Workflow queued"),
        t("{name} · {count} jobs", {
          name: response.run.name,
          count: response.run.counts.total,
        }),
      );
      onRunCreated(response.run);
    } catch (error) {
      setSubmitError(errorMessage(error, locale));
    } finally {
      setSubmitting(false);
    }
  };

  const estimatedItems = selectedTemplate
    ? estimateItemCount(selectedTemplate, slotBindings, shots, promptText)
    : 0;
  const totalUploadedRefs = useMemo(
    () =>
      Object.values(slotBindings).reduce((sum, ids) => sum + ids.length, 0),
    [slotBindings],
  );
  const promptLineCount = useMemo(
    () => parsePromptFileLines(promptText).length,
    [promptText],
  );

  const firstSourceRefForMask = useMemo(() => {
    if (!selectedTemplate) return null;
    for (const slot of selectedTemplate.slots) {
      if (slot.mask) continue;
      const ids = slotBindings[slot.key];
      if (ids && ids.length > 0) {
        return ids[0];
      }
    }
    return null;
  }, [selectedTemplate, slotBindings]);

  const renderTemplateCard = (template: WorkflowTemplate) => (
    <TemplateCard
      key={template.id}
      template={template}
      categoryLabel={categories.find((item) => item.id === template.category)?.label ?? template.category}
      modelBackends={modelBackends}
      busy={importingStaged}
      confirmingDelete={confirmDeleteId === template.id}
      isFavorite={favoriteSet.has(template.id)}
      onToggleFavorite={() => toggleFavorite(template.id)}
      onUse={() => void handleSelectTemplate(template)}
      onExport={() => handleExportTemplateJson(template)}
      onDuplicate={() => onDuplicateTemplate(template)}
      onEdit={() => onEditTemplate(template)}
      onAskDelete={() => setConfirmDeleteId(template.id)}
      onDelete={() => {
        setConfirmDeleteId(null);
        onDeleteTemplate(template);
      }}
    />
  );

  const steps: Array<{ id: WizardStep; label: string }> = [
    { id: 1, label: t("1. Choose template") },
    { id: 2, label: t("2. Upload photos") },
    { id: 3, label: t("3. Review & run") },
  ];

  return {
    templates,
    modelBackends,
    sizes,
    enhancementPresets,
    outputSide,
    categories,
    toggleLabels,
    editResolution,
    recentReferences,
    stagedImageIds,
    onClearStagedImages,
    reusePayload,
    onReuseHandled,
    onReferenceUploaded,
    onCreateTemplate,
    onImportTemplate,
    onEditTemplate,
    onDuplicateTemplate,
    onDeleteTemplate,
    onRunCreated,
    onNotify,
    locale,
    t,
    step,
    setStep,
    categoryFilter,
    setCategoryFilter,
    favoriteCount,
    toggleFavorite,
    searchQuery,
    setSearchQuery,
    selectedTemplateId,
    setSelectedTemplateId,
    slotBindings,
    setSlotBindings,
    referenceQualityById,
    recordReferenceQuality,
    variableValues,
    setVariableValues,
    uploadingSlot,
    setUploadingSlot,
    uploadError,
    setUploadError,
    pickerSlot,
    setPickerSlot,
    galleryPickerSlot,
    setGalleryPickerSlot,
    maskPainterSlot,
    setMaskPainterSlot,
    importingStaged,
    setImportingStaged,
    promptText,
    setPromptText,
    perImagePrompt,
    setPerImagePrompt,
    shots,
    setShots,
    runName,
    setRunName,
    selectedModel,
    setSelectedModel,
    run,
    setRun,
    updateRun,
    preview,
    setPreview,
    previewLoading,
    setPreviewLoading,
    previewError,
    setPreviewError,
    submitting,
    setSubmitting,
    submitError,
    setSubmitError,
    confirmDeleteId,
    setConfirmDeleteId,
    promptTextareaRef,
    selectedTemplate,
    selectedBackend,
    activeRefMode,
    initializeTemplateState,
    handleSelectTemplate,
    handleExportTemplateJson,
    handleImportTemplateFile,
    filteredTemplates,
    availableTemplates,
    unavailableTemplates,
    validationIssues,
    buildSubmission,
    handleUploadFiles,
    handleAttachExisting,
    handleRemoveRef,
    handleImportPromptFile,
    insertTokenIntoPrompt,
    handleLaunch,
    estimatedItems,
    totalUploadedRefs,
    promptLineCount,
    firstSourceRefForMask,
    renderTemplateCard,
    steps,
  };
}

export type WorkflowWizardState = ReturnType<typeof useWorkflowWizard>;
