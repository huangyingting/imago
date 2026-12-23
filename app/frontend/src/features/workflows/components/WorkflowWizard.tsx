import {
  AlertCircle,
  ArrowLeft,
  ArrowRight,
  Brush,
  Check,
  Copy,
  Download,
  FileJson2,
  FileText,
  ImagePlus,
  Images,
  Pencil,
  Play,
  Plus,
  RotateCcw,
  Sparkles,
  Trash2,
  Upload,
  X,
} from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import { isMessageKey, serviceLabel, useI18n, type Translate } from "../../../i18n";
import { api } from "../../../lib/api";
import type {
  IdentityReference,
  ModelBackend,
  NumericRange,
  SizePresetOption,
  WorkflowRun,
  WorkflowRunPreview,
  WorkflowRunSettings,
  WorkflowRunSubmission,
  WorkflowSeedStrategy,
  WorkflowTemplate,
  WorkflowTemplateCategory,
  WorkflowTemplateDraft,
  WorkflowTemplateShot,
  WorkflowTemplateSlot,
} from "../../../types/api";
import {
  defaultVariableValues,
  estimateItemCount,
  modelDisplayName,
  parseImportedTemplateJson,
  parsePromptFileLines,
  declaredReferenceMode,
  referenceModeForTemplate,
  referenceThumbnailUrl,
  SHOT_ASPECT_PRESETS,
  shotAspectPresetId,
  shotLabel,
  slotDescription,
  slotLabel,
  slotValidationIssues,
  templateDescription,
  templateTitle,
  templateToExportJson,
  uploadKindForSlot,
  variableDescription,
  variableLabel,
  variableOptionLabel,
  variablePlaceholder,
} from "../domain";
import { GalleryPickerModal } from "./GalleryPickerModal";
import { MaskPainterModal } from "./MaskPainterModal";

export interface WizardReusePayload {
  templateId: string;
  name: string;
  model?: string;
  slots: Record<string, string[]>;
  variables?: Record<string, string>;
  settings?: WorkflowRunSettings;
  token: number;
}

interface WorkflowWizardProps {
  templates: WorkflowTemplate[];
  modelBackends: Record<string, ModelBackend>;
  sizes: SizePresetOption[];
  /** Bounds of a requested output side; null until the service lists them. */
  outputSide: Required<NumericRange> | null;
  /** Template categories in display order, as the service publishes them. */
  categories: Array<{ id: WorkflowTemplateCategory; label: string }>;
  /** Labels of the backend toggles a template may set. */
  toggleLabels: Record<string, string>;
  recentReferences: IdentityReference[];
  stagedImageIds?: string[];
  onClearStagedImages?: () => void;
  reusePayload: WizardReusePayload | null;
  onReuseHandled: (token: number) => void;
  onReferenceUploaded: (ref: IdentityReference) => void;
  onCreateTemplate: () => void;
  onImportTemplate?: (draft: WorkflowTemplateDraft) => void;
  onEditTemplate: (template: WorkflowTemplate) => void;
  onDuplicateTemplate: (template: WorkflowTemplate) => void;
  onDeleteTemplate: (template: WorkflowTemplate) => void;
  onRunCreated: (run: WorkflowRun) => void;
  onNotify: (tone: "success" | "error" | "info", title: string, detail?: string) => void;
}

type WizardStep = 1 | 2 | 3;


function modeBadgeText(
  template: WorkflowTemplate,
  t: Translate,
): string {
  if (template.execution_mode === "fanout") {
    return t("{count} shots", { count: template.shots.length });
  }
  if (template.execution_mode === "per_image") {
    return t("Per photo");
  }
  return t("Prompt file");
}

export function WorkflowWizard({
  templates,
  modelBackends,
  sizes,
  outputSide,
  categories,
  toggleLabels,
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
    "all" | WorkflowTemplateCategory
  >("all");
  const [searchQuery, setSearchQuery] = useState("");
  const [selectedTemplateId, setSelectedTemplateId] = useState<string | null>(
    null,
  );
  const [slotBindings, setSlotBindings] = useState<Record<string, string[]>>(
    {},
  );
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
  const [useSourceSize, setUseSourceSize] = useState(false);
  const [width, setWidth] = useState("1024");
  const [height, setHeight] = useState("1536");
  const [referenceVariant, setReferenceVariant] = useState("");
  const [referenceStrength, setReferenceStrength] = useState("");
  const [seedStrategy, setSeedStrategy] =
    useState<WorkflowSeedStrategy>("incremental");
  const [baseSeed, setBaseSeed] = useState("");
  const [toggles, setToggles] = useState<Record<string, boolean>>({});
  const [seedvr2Enabled, setSeedvr2Enabled] = useState(false);
  const [tonalBalanceEnabled, setTonalBalanceEnabled] = useState(false);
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
      const settings = overrides?.settings ?? {};
      setUseSourceSize(
        Boolean(settings.use_source_size ?? defaults.use_source_size),
      );
      setWidth(String(settings.width ?? defaults.width ?? 1024));
      setHeight(String(settings.height ?? defaults.height ?? 1536));
      setReferenceVariant(
        String(settings.reference_variant ?? defaults.reference_variant ?? ""),
      );
      const initialStrength =
        settings.reference_strength ?? defaults.reference_strength;
      setReferenceStrength(
        initialStrength != null ? String(initialStrength) : "",
      );
      setSeedStrategy(
        settings.seed_strategy ?? defaults.seed_strategy ?? "incremental",
      );
      setBaseSeed(
        settings.seed != null ? String(settings.seed) : "",
      );
      setToggles({
        ...(defaults.toggles ?? {}),
        ...(settings.toggles ?? {}),
      });
      setSeedvr2Enabled(Boolean(settings.seedvr2 ?? defaults.seedvr2));
      setTonalBalanceEnabled(
        Boolean(settings.tonal_balance ?? defaults.tonal_balance),
      );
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
      const primarySlot =
        template.slots.find((slot) => !slot.mask && slot.multiple && slot.required) ??
        template.slots.find((slot) => !slot.mask && slot.required) ??
        template.slots.find((slot) => !slot.mask) ??
        template.slots[0];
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
            error instanceof Error ? error.message : String(error),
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
    const blob = new Blob([json], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = `${template.id}.json`;
    document.body.append(anchor);
    anchor.click();
    anchor.remove();
    window.setTimeout(() => URL.revokeObjectURL(url), 10_000);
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
        error instanceof Error ? error.message : String(error),
      );
    }
  };

  const filteredTemplates = useMemo(() => {
    const query = searchQuery.trim().toLowerCase();
    return templates.filter((item) => {
      if (categoryFilter !== "all" && item.category !== categoryFilter) {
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
  }, [templates, categoryFilter, searchQuery, locale]);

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
    const parsedWidth = Number.parseInt(width, 10);
    const parsedHeight = Number.parseInt(height, 10);
    const parsedSeed =
      baseSeed.trim() !== "" ? Number.parseInt(baseSeed.trim(), 10) : null;
    const parsedStrength =
      referenceStrength.trim() !== ""
        ? Number.parseFloat(referenceStrength.trim())
        : null;
    const backendToggleIds = selectedBackend?.backend_params ?? [];
    const activeToggles: Record<string, boolean> = {};
    for (const key of backendToggleIds) {
      if (typeof toggles[key] === "boolean") {
        activeToggles[key] = toggles[key];
      }
    }
    const effectiveVariant =
      activeRefMode?.variants && activeRefMode.variants.length > 0
        ? (activeRefMode.variants.includes(referenceVariant)
            ? referenceVariant
            : activeRefMode.variants[0])
        : undefined;
    const settings: WorkflowRunSettings = {
      use_source_size: useSourceSize && Boolean(activeRefMode?.source_canvas),
      ...(!useSourceSize || !activeRefMode?.source_canvas
        ? {
            ...(Number.isFinite(parsedWidth) && parsedWidth >= (outputSide?.min ?? 1)
              ? { width: parsedWidth }
              : {}),
            ...(Number.isFinite(parsedHeight) && parsedHeight >= (outputSide?.min ?? 1)
              ? { height: parsedHeight }
              : {}),
          }
        : {}),
      ...(effectiveVariant ? { reference_variant: effectiveVariant } : {}),
      ...(activeRefMode?.strength &&
      parsedStrength !== null &&
      Number.isFinite(parsedStrength)
        ? { reference_strength: parsedStrength }
        : {}),
      seed_strategy: seedStrategy,
      ...(parsedSeed !== null && Number.isFinite(parsedSeed) && parsedSeed >= 0
        ? { seed: parsedSeed }
        : {}),
      toggles: activeToggles,
      seedvr2: seedvr2Enabled,
      tonal_balance: tonalBalanceEnabled,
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
    width,
    height,
    baseSeed,
    referenceVariant,
    referenceStrength,
    selectedBackend,
    toggles,
    useSourceSize,
    activeRefMode,
    seedStrategy,
    seedvr2Enabled,
    tonalBalanceEnabled,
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
            error instanceof Error ? error.message : String(error),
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
        const blob = file.type
          ? file
          : new Blob([await file.arrayBuffer()], { type: "image/png" });
        const response =
          uploadKind === "identity"
            ? await api.uploadReferenceImage(blob)
            : await api.uploadEditReference(blob, uploadKind);
        uploadedIds.push(response.reference.id);
        onReferenceUploaded(response.reference);
      }
      setSlotBindings((prev) => ({
        ...prev,
        [slot.key]: slot.multiple
          ? [...(prev[slot.key] ?? []), ...uploadedIds].slice(0, slot.max_items)
          : uploadedIds.slice(0, 1),
      }));
    } catch (error) {
      setUploadError(error instanceof Error ? error.message : String(error));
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
    const payload = buildSubmission();
    if (!payload) return;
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
      setSubmitError(error instanceof Error ? error.message : String(error));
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

  const renderTemplateCard = (template: WorkflowTemplate) => {
    const eligibleCount = template.eligible_models.length;
    const unavailable = eligibleCount === 0;
    const title = templateTitle(template, locale);
    const description = templateDescription(template, locale);
    const shotPreviews =
      template.execution_mode === "fanout" ? template.shots.slice(0, 3) : [];
    const extraShots =
      template.execution_mode === "fanout"
        ? Math.max(0, template.shots.length - shotPreviews.length)
        : 0;
    return (
      <article
        key={template.id}
        className={`workflow-card ${unavailable ? "is-unavailable" : ""}`}
      >
        <div className="workflow-card__top">
          <span className="workflow-badge">
            {serviceLabel(
              categories.find((item) => item.id === template.category)?.label ?? template.category,
              locale,
              t,
            )}
          </span>
          <span className="workflow-badge workflow-badge--muted">
            {modeBadgeText(template, t)}
          </span>
          {!template.builtin && (
            <span className="workflow-badge workflow-badge--custom">
              {t("Custom")}
            </span>
          )}
        </div>

        <h3 className="workflow-card__title">{title}</h3>
        <p className="workflow-card__desc">{description}</p>

        <div className="workflow-card__slots">
          {template.slots.map((slot) => (
            <span
              key={slot.key}
              className={`workflow-slot-chip ${slot.required ? "is-required" : ""}`}
            >
              {slotLabel(slot, locale)}
              {slot.multiple ? ` (1–${slot.max_items})` : ""}
            </span>
          ))}
        </div>

        {shotPreviews.length > 0 && (
          <div
            className="workflow-card__shots"
            aria-label={t("Included shots")}
          >
            {shotPreviews.map((shot) => (
              <span key={shot.id} className="workflow-shot-preview-chip">
                {shotLabel(shot, locale)}
              </span>
            ))}
            {extraShots > 0 && (
              <span className="workflow-shot-preview-chip workflow-shot-preview-chip--more">
                +{extraShots}
              </span>
            )}
          </div>
        )}

        <div className="workflow-card__meta">
          {unavailable ? (
            <span className="workflow-card__warn">
              <AlertCircle size={13} aria-hidden="true" />
              {t("No compatible model installed")}
            </span>
          ) : (
            <span className="workflow-card__ready">
              <Sparkles size={13} aria-hidden="true" />
              {template.recommended_model
                ? modelDisplayName(template.recommended_model, modelBackends)
                : t("{count} compatible models", {
                    count: eligibleCount,
                  })}
            </span>
          )}
        </div>

        <div className="workflow-card__foot">
          <button
            type="button"
            className="button button--primary button--sm"
            disabled={unavailable || importingStaged}
            onClick={() => void handleSelectTemplate(template)}
          >
            <span>
              {importingStaged ? t("Loading…") : t("Use template")}
            </span>
            <ArrowRight size={14} aria-hidden="true" />
          </button>

          <div className="workflow-card__icon-actions">
            <button
              type="button"
              className="icon-button"
              title={t("Export template JSON")}
              aria-label={t("Export template JSON")}
              onClick={() => handleExportTemplateJson(template)}
            >
              <Download size={14} aria-hidden="true" />
            </button>
            <button
              type="button"
              className="icon-button"
              title={t("Duplicate as custom")}
              aria-label={t("Duplicate as custom")}
              onClick={() => onDuplicateTemplate(template)}
            >
              <Copy size={14} aria-hidden="true" />
            </button>
            {!template.builtin && (
              <>
                <button
                  type="button"
                  className="icon-button"
                  title={t("Edit template")}
                  aria-label={t("Edit template")}
                  onClick={() => onEditTemplate(template)}
                >
                  <Pencil size={14} aria-hidden="true" />
                </button>
                {confirmDeleteId === template.id ? (
                  <button
                    type="button"
                    className="button button--danger button--sm"
                    onClick={() => {
                      setConfirmDeleteId(null);
                      onDeleteTemplate(template);
                    }}
                  >
                    {t("Confirm delete")}
                  </button>
                ) : (
                  <button
                    type="button"
                    className="icon-button"
                    title={t("Delete template")}
                    aria-label={t("Delete template")}
                    onClick={() => setConfirmDeleteId(template.id)}
                  >
                    <Trash2 size={14} aria-hidden="true" />
                  </button>
                )}
              </>
            )}
          </div>
        </div>
      </article>
    );
  };

  const steps: Array<{ id: WizardStep; label: string }> = [
    { id: 1, label: t("1. Choose template") },
    { id: 2, label: t("2. Upload photos") },
    { id: 3, label: t("3. Review & run") },
  ];

  return (
    <div className="workflow-wizard">
      <nav
        className="workflow-steps"
        aria-label={t("Workflow wizard steps")}
      >
        {steps.map((item) => {
          const completed = step > item.id;
          const active = step === item.id;
          const clickable =
            item.id === 1 ||
            (item.id === 2 && selectedTemplate !== null) ||
            (item.id === 3 &&
              selectedTemplate !== null &&
              validationIssues.length === 0);
          return (
            <button
              key={item.id}
              type="button"
              className={`workflow-step ${active ? "is-active" : ""} ${completed ? "is-done" : ""}`}
              disabled={!clickable}
              aria-current={active ? "step" : undefined}
              onClick={() => clickable && setStep(item.id)}
            >
              <span className="workflow-step__dot">
                {completed ? <Check size={12} aria-hidden="true" /> : item.id}
              </span>
              <span>{item.label}</span>
            </button>
          );
        })}
      </nav>

      {step === 1 && (
        <section className="workflow-catalog">
          <div className="workflow-catalog__bar">
            <div
              className="workflow-category-pills"
              role="tablist"
              aria-label={t("Template categories")}
            >
              {[{ id: "all" as const, label: t("All templates") }, ...categories.map((cat) => ({
                id: cat.id, label: serviceLabel(cat.label, locale, t),
              }))].map((cat) => (
                <button
                  key={cat.id}
                  type="button"
                  role="tab"
                  aria-selected={categoryFilter === cat.id}
                  className={`workflow-pill ${categoryFilter === cat.id ? "is-active" : ""}`}
                  onClick={() => setCategoryFilter(cat.id)}
                >
                  {cat.label}
                </button>
              ))}
            </div>
            <div className="workflow-catalog__actions">
              <input
                type="search"
                className="workflow-search"
                value={searchQuery}
                onChange={(event) => setSearchQuery(event.target.value)}
                placeholder={t("Search templates…")}
                aria-label={t("Search templates…")}
              />
              {onImportTemplate && (
                <label className="button button--ghost workflow-file-button">
                  <FileJson2 size={15} aria-hidden="true" />
                  <span>{t("Import JSON")}</span>
                  <input
                    type="file"
                    accept=".json,application/json"
                    onChange={(event) => {
                      const file = event.target.files?.[0];
                      if (file) {
                        void handleImportTemplateFile(file);
                        event.target.value = "";
                      }
                    }}
                  />
                </label>
              )}
              <button
                type="button"
                className="button button--primary"
                onClick={onCreateTemplate}
              >
                <Plus size={15} aria-hidden="true" />
                <span>{t("New template")}</span>
              </button>
            </div>
          </div>

          {stagedImageIds.length > 0 && (
            <div className="workflow-staged-banner">
              <div className="workflow-staged-banner__text">
                <Images size={15} aria-hidden="true" />
                <span>
                  {t(
                    "{count} photo(s) selected from Gallery — pick a template below to auto-fill them.",
                    { count: stagedImageIds.length },
                  )}
                </span>
              </div>
              {onClearStagedImages && (
                <button
                  type="button"
                  className="button button--ghost button--sm"
                  onClick={onClearStagedImages}
                >
                  {t("Clear")}
                </button>
              )}
            </div>
          )}

          {filteredTemplates.length === 0 ? (
            <div className="workflow-empty">
              <p>{t("No templates match your filter.")}</p>
            </div>
          ) : (
            <>
              {availableTemplates.length > 0 && (
                <div className="workflow-card-grid">
                  {availableTemplates.map((template) =>
                    renderTemplateCard(template),
                  )}
                </div>
              )}

              {unavailableTemplates.length > 0 && (
                <details
                  className="workflow-unavailable-group"
                  open={availableTemplates.length === 0}
                >
                  <summary className="workflow-unavailable-group__summary">
                    <span>
                      {t("Unavailable templates ({count}) — missing required model", {
                        count: unavailableTemplates.length,
                      })}
                    </span>
                  </summary>
                  <div className="workflow-card-grid">
                    {unavailableTemplates.map((template) =>
                      renderTemplateCard(template),
                    )}
                  </div>
                </details>
              )}
            </>
          )}
        </section>
      )}

      {step === 2 && selectedTemplate && (
        <section className="workflow-stage">
          <div className="workflow-stage__head">
            <div>
              <h2>{templateTitle(selectedTemplate, locale)}</h2>
              <p>{templateDescription(selectedTemplate, locale)}</p>
            </div>
            <button
              type="button"
              className="button button--ghost button--sm"
              onClick={() => setStep(1)}
            >
              <ArrowLeft size={14} aria-hidden="true" />
              <span>{t("Change template")}</span>
            </button>
          </div>

          {uploadError && (
            <p className="workflow-inline-error" role="alert">
              {uploadError}
            </p>
          )}

          <div className="workflow-slots-grid">
            {selectedTemplate.slots.map((slot) => {
              const boundIds = slotBindings[slot.key] ?? [];
              const canAddMore = slot.multiple
                ? boundIds.length < slot.max_items
                : boundIds.length === 0;
              const isUploading = uploadingSlot === slot.key;
              const displaySlotLabel = slotLabel(slot, locale);
              const displaySlotDesc = slotDescription(slot, locale);
              return (
                <div key={slot.key} className="workflow-slot-card">
                  <div className="workflow-slot-card__head">
                    <div>
                      <h3>
                        {displaySlotLabel}
                        <span
                          className={`workflow-slot-req ${slot.required ? "is-required" : ""}`}
                        >
                          {slot.required ? t("Required") : t("Optional")}
                        </span>
                      </h3>
                      {displaySlotDesc && (
                        <p className="workflow-slot-card__desc">
                          {displaySlotDesc}
                        </p>
                      )}
                    </div>
                    <span className="workflow-slot-count">
                      {boundIds.length} / {slot.max_items}
                    </span>
                  </div>

                  {boundIds.length > 0 && (
                    <div className="workflow-thumb-grid">
                      {boundIds.map((refId, index) => (
                        <div key={`${refId}-${index}`} className="workflow-thumb">
                          <img
                            src={referenceThumbnailUrl(refId)}
                            alt={`${displaySlotLabel} ${index + 1}`}
                          />
                          <span className="workflow-thumb__index">
                            {index + 1}
                          </span>
                          <button
                            type="button"
                            className="workflow-thumb__remove"
                            aria-label={t("Remove photo")}
                            onClick={() => handleRemoveRef(slot.key, index)}
                          >
                            <X size={12} aria-hidden="true" />
                          </button>
                        </div>
                      ))}
                    </div>
                  )}

                  <div
                    className={`workflow-dropzone ${!canAddMore ? "is-full" : ""}`}
                    onDragOver={(event) => {
                      event.preventDefault();
                    }}
                    onDrop={(event) => {
                      event.preventDefault();
                      if (event.dataTransfer.files?.length) {
                        void handleUploadFiles(slot, event.dataTransfer.files);
                      }
                    }}
                  >
                    <label className="workflow-dropzone__trigger">
                      <input
                        type="file"
                        accept="image/*"
                        multiple={slot.multiple}
                        disabled={isUploading}
                        onChange={(event) => {
                          if (event.target.files?.length) {
                            void handleUploadFiles(slot, event.target.files);
                            event.target.value = "";
                          }
                        }}
                      />
                      <Upload size={16} aria-hidden="true" />
                      <span>
                        {isUploading
                          ? t("Uploading…")
                          : slot.multiple
                            ? t("Drop photos here or click to upload")
                            : boundIds.length > 0
                              ? t("Replace photo")
                              : t("Drop a photo here or click to upload")}
                      </span>
                    </label>
                    <div className="workflow-dropzone__buttons">
                      <button
                        type="button"
                        className="button button--ghost button--sm"
                        onClick={() => setGalleryPickerSlot(slot)}
                      >
                        <Images size={14} aria-hidden="true" />
                        <span>{t("From Gallery")}</span>
                      </button>
                      {slot.mask && (
                        <button
                          type="button"
                          className="button button--ghost button--sm"
                          onClick={() => setMaskPainterSlot(slot)}
                        >
                          <Brush size={14} aria-hidden="true" />
                          <span>{t("Paint mask")}</span>
                        </button>
                      )}
                      {recentReferences.length > 0 && (
                        <button
                          type="button"
                          className="button button--ghost button--sm"
                          onClick={() =>
                            setPickerSlot((cur) =>
                              cur === slot.key ? null : slot.key,
                            )
                          }
                        >
                          <ImagePlus size={14} aria-hidden="true" />
                          <span>{t("Pick recent")}</span>
                        </button>
                      )}
                    </div>
                  </div>

                  {pickerSlot === slot.key && recentReferences.length > 0 && (
                    <div className="workflow-recent-picker">
                      {recentReferences.slice(0, 12).map((ref) => (
                        <button
                          key={ref.id}
                          type="button"
                          className="workflow-recent-picker__item"
                          onClick={() => handleAttachExisting(slot, ref.id)}
                          title={ref.id}
                        >
                          <img
                            src={ref.thumbnail_url || referenceThumbnailUrl(ref.id)}
                            alt={ref.id}
                          />
                        </button>
                      ))}
                    </div>
                  )}
                </div>
              );
            })}
          </div>

          {(selectedTemplate.variables?.length ?? 0) > 0 && (
            <div className="workflow-prompt-panel workflow-variables-panel">
              <div className="workflow-prompt-panel__head">
                <div>
                  <h3>{t("Template options")}</h3>
                  <p>
                    {t(
                      "Customize the prompt variables applied across every generated shot.",
                    )}
                  </p>
                </div>
              </div>
              <div className="workflow-variables-grid">
                {(selectedTemplate.variables ?? []).map((variable) => {
                  const currentValue =
                    variableValues[variable.key] ?? variable.default ?? "";
                  const varLabel = variableLabel(variable, locale);
                  const varDesc = variableDescription(variable, locale);
                  const varPlaceholder = variablePlaceholder(variable, locale);
                  return (
                    <label
                      key={variable.key}
                      className="workflow-field workflow-variable-field"
                    >
                      <span className="workflow-variable-field__label">
                        <span>{varLabel}</span>
                        <span
                          className={`workflow-slot-req ${variable.required ? "is-required" : ""}`}
                        >
                          {variable.required ? t("Required") : t("Optional")}
                        </span>
                      </span>
                      {variable.kind === "select" &&
                      (variable.options?.length ?? 0) > 0 ? (
                        <select
                          value={currentValue}
                          onChange={(event) =>
                            setVariableValues((prev) => ({
                              ...prev,
                              [variable.key]: event.target.value,
                            }))
                          }
                        >
                          {(variable.options ?? []).map((opt) => (
                            <option key={opt.value} value={opt.value}>
                              {variableOptionLabel(opt, locale)}
                            </option>
                          ))}
                        </select>
                      ) : (
                        <input
                          type="text"
                          value={currentValue}
                          placeholder={varPlaceholder || ""}
                          onChange={(event) =>
                            setVariableValues((prev) => ({
                              ...prev,
                              [variable.key]: event.target.value,
                            }))
                          }
                        />
                      )}
                      {varDesc && (
                        <small className="workflow-variable-field__desc">
                          {varDesc}
                        </small>
                      )}
                    </label>
                  );
                })}
              </div>
            </div>
          )}

          {selectedTemplate.execution_mode === "prompt_file" && (
            <div className="workflow-prompt-panel">
              <div className="workflow-prompt-panel__head">
                <div>
                  <h3>{t("Prompt file")}</h3>
                  <p>
                    {t(
                      "One prompt per line. Lines starting with # are ignored. Click a reference chip to insert it.",
                    )}
                  </p>
                </div>
                <label className="button button--ghost button--sm workflow-file-button">
                  <FileText size={14} aria-hidden="true" />
                  <span>{t("Import .txt file")}</span>
                  <input
                    type="file"
                    accept=".txt,.prompt,text/plain"
                    onChange={(event) => {
                      const file = event.target.files?.[0];
                      if (file) {
                        void handleImportPromptFile(file);
                        event.target.value = "";
                      }
                    }}
                  />
                </label>
              </div>

              {(totalUploadedRefs > 0 ||
                (selectedTemplate.variables?.length ?? 0) > 0) && (
                <div className="workflow-token-bar">
                  <span className="workflow-token-bar__label">
                    {t("Insert token:")}
                  </span>
                  {Array.from({ length: totalUploadedRefs }, (_, idx) => {
                    const token = `{{ref${idx + 1}}}`;
                    return (
                      <button
                        key={token}
                        type="button"
                        className="workflow-token-chip"
                        onClick={() => insertTokenIntoPrompt(token)}
                      >
                        {token}
                      </button>
                    );
                  })}
                  {(selectedTemplate.variables ?? []).map((variable) => {
                    const token = `{{${variable.key}}}`;
                    return (
                      <button
                        key={token}
                        type="button"
                        className="workflow-token-chip"
                        onClick={() => insertTokenIntoPrompt(token)}
                      >
                        {token}
                      </button>
                    );
                  })}
                </div>
              )}

              <textarea
                ref={promptTextareaRef}
                className="workflow-prompt-textarea"
                rows={7}
                value={promptText}
                onChange={(event) => setPromptText(event.target.value)}
                placeholder={t(
                  "# One scene per line\nEditorial portrait of the person in {{ref1}}, golden hour park...\nStudio headshot of {{ref1}} wearing tailored jacket...",
                )}
              />
              <p className="workflow-prompt-panel__count">
                {t("{count} prompt lines ready", { count: promptLineCount })}
              </p>
            </div>
          )}

          {selectedTemplate.execution_mode === "per_image" && (
            <details
              className="workflow-prompt-panel workflow-prompt-details"
              open={
                !selectedTemplate.default_prompt && !activeRefMode?.default_prompt
              }
            >
              <summary className="workflow-prompt-details__summary">
                <span>{t("Advanced: customize batch edit prompt")}</span>
              </summary>
              <div className="workflow-prompt-details__body">
                <p className="workflow-muted">
                  {activeRefMode?.default_prompt
                    ? t(
                        "Optional note — this edit runs on each uploaded photo without one.",
                      )
                    : t(
                        "Applied to every uploaded photo. Use {{source}} to refer to each photo.",
                      )}
                </p>
                <textarea
                  className="workflow-prompt-textarea"
                  rows={3}
                  value={perImagePrompt}
                  onChange={(event) => setPerImagePrompt(event.target.value)}
                  placeholder={t("Describe the edit to run on each photo…")}
                />
              </div>
            </details>
          )}

          <footer className="workflow-stage__foot">
            <button
              type="button"
              className="button button--ghost"
              onClick={() => setStep(1)}
            >
              <ArrowLeft size={15} aria-hidden="true" />
              <span>{t("Previous step")}</span>
            </button>
            <div className="workflow-stage__next">
              {validationIssues.length > 0 && (
                <span className="workflow-stage__hint">
                  {t("Missing: {items}", {
                    items: validationIssues.join(", "),
                  })}
                </span>
              )}
              <button
                type="button"
                className="button button--primary"
                disabled={validationIssues.length > 0 || uploadingSlot !== null}
                onClick={() => setStep(3)}
              >
                <span>{t("Review & configure")}</span>
                <ArrowRight size={15} aria-hidden="true" />
              </button>
            </div>
          </footer>
        </section>
      )}

      {step === 3 && selectedTemplate && (
        <section className="workflow-review">
          <div className="workflow-review__main">
            <div className="workflow-stage__head">
              <div>
                <h2>{t("Review shots & compiled prompts")}</h2>
                <p>
                  {selectedTemplate.execution_mode === "fanout"
                    ? t(
                        "Toggle individual shots or customize any prompt before queuing.",
                      )
                    : t(
                        "Each row below will be queued as a standard image job using the selected model.",
                      )}
                </p>
              </div>
              <button
                type="button"
                className="button button--ghost button--sm"
                onClick={() => setStep(2)}
              >
                <ArrowLeft size={14} aria-hidden="true" />
                <span>{t("Edit inputs")}</span>
              </button>
            </div>

            {previewError && (
              <p className="workflow-inline-error" role="alert">
                {previewError}
              </p>
            )}

            {selectedTemplate.execution_mode === "fanout" ? (
              <div className="workflow-shot-list">
                {shots.map((shot, idx) => {
                  const compiled = preview?.items.find(
                    (item) => item.shot_id === shot.id,
                  );
                  const originalShot = selectedTemplate.shots.find(
                    (item) => item.id === shot.id,
                  );
                  const promptModified =
                    originalShot != null && shot.prompt !== originalShot.prompt;
                  const dimsText = compiled?.use_source_size
                    ? t("Source size")
                    : compiled?.width && compiled?.height
                      ? `${compiled.width}×${compiled.height}`
                      : null;
                  return (
                    <div
                      key={shot.id}
                      className={`workflow-shot-row ${shot.enabled ? "" : "is-disabled"}`}
                    >
                      <div className="workflow-shot-row__head">
                        <label className="workflow-check">
                          <input
                            type="checkbox"
                            checked={shot.enabled}
                            onChange={(event) =>
                              setShots((prev) =>
                                prev.map((item, i) =>
                                  i === idx
                                    ? { ...item, enabled: event.target.checked }
                                    : item,
                                ),
                              )
                            }
                          />
                          <strong>{shotLabel(shot, locale)}</strong>
                        </label>
                        <div className="workflow-shot-row__controls">
                          <select
                            className="workflow-shot-aspect"
                            aria-label={t("Shot aspect ratio")}
                            disabled={!shot.enabled}
                            value={shotAspectPresetId(shot)}
                            onChange={(event) => {
                              const preset = SHOT_ASPECT_PRESETS.find(
                                (p) => p.id === event.target.value,
                              );
                              if (!preset) return;
                              setShots((prev) =>
                                prev.map((item, i) =>
                                  i === idx
                                    ? {
                                        ...item,
                                        width: preset.width,
                                        height: preset.height,
                                        use_source_size: Boolean(
                                          preset.use_source_size,
                                        ),
                                      }
                                    : item,
                                ),
                              );
                            }}
                          >
                            {SHOT_ASPECT_PRESETS.filter(
                              (preset) =>
                                preset.id !== "source" ||
                                Boolean(activeRefMode?.source_canvas),
                            ).map((preset) => (
                              <option key={preset.id} value={preset.id}>
                                {isMessageKey(preset.label)
                                  ? t(preset.label)
                                  : preset.label}
                              </option>
                            ))}
                          </select>
                          {promptModified && originalShot && (
                            <button
                              type="button"
                              className="icon-button"
                              title={t("Reset prompt to default")}
                              aria-label={t("Reset prompt to default")}
                              onClick={() =>
                                setShots((prev) =>
                                  prev.map((item, i) =>
                                    i === idx
                                      ? { ...item, prompt: originalShot.prompt }
                                      : item,
                                  ),
                                )
                              }
                            >
                              <RotateCcw size={13} aria-hidden="true" />
                            </button>
                          )}
                          {dimsText && (
                            <span className="workflow-shot-row__seed">
                              {dimsText}
                            </span>
                          )}
                          {compiled && (
                            <span className="workflow-shot-row__seed">
                              {t("Seed")} {compiled.seed}
                            </span>
                          )}
                        </div>
                      </div>
                      <textarea
                        rows={2}
                        disabled={!shot.enabled}
                        value={shot.prompt}
                        onChange={(event) =>
                          setShots((prev) =>
                            prev.map((item, i) =>
                              i === idx
                                ? { ...item, prompt: event.target.value }
                                : item,
                            ),
                          )
                        }
                      />
                      {shot.enabled && compiled && (
                        <p className="workflow-shot-row__compiled">
                          <span>{t("Compiled:")}</span> {compiled.prompt}
                        </p>
                      )}
                    </div>
                  );
                })}
              </div>
            ) : (
              <div className="workflow-preview-list">
                {previewLoading && !preview && (
                  <p className="workflow-muted">{t("Building job preview…")}</p>
                )}
                {(preview?.items ?? []).map((item) => {
                  const dimsText = item.use_source_size
                    ? t("Source size")
                    : item.width && item.height
                      ? `${item.width}×${item.height}`
                      : null;
                  return (
                    <div key={item.index} className="workflow-preview-row">
                      {item.source_reference_id && (
                        <img
                          className="workflow-preview-row__thumb"
                          src={referenceThumbnailUrl(item.source_reference_id)}
                          alt={item.label}
                        />
                      )}
                      <div className="workflow-preview-row__body">
                        <div className="workflow-preview-row__head">
                          <strong>
                            #{item.index + 1} · {item.label}
                          </strong>
                          <div className="workflow-shot-row__controls">
                            {dimsText && (
                              <span className="workflow-shot-row__seed">
                                {dimsText}
                              </span>
                            )}
                            <span className="workflow-shot-row__seed">
                              {t("Seed")} {item.seed}
                            </span>
                          </div>
                        </div>
                        <p className="workflow-preview-row__prompt">
                          {item.prompt || t("(Automatic background removal)")}
                        </p>
                      </div>
                    </div>
                  );
                })}
              </div>
            )}
          </div>

          <aside className="workflow-review__rail">
            <h3>{t("Run settings")}</h3>

            <label className="workflow-field">
              <span>{t("Run name")}</span>
              <input
                type="text"
                value={runName}
                onChange={(event) => setRunName(event.target.value)}
              />
            </label>

            <label className="workflow-field">
              <span>{t("Model")}</span>
              <select
                value={selectedModel}
                onChange={(event) => setSelectedModel(event.target.value)}
              >
                {selectedTemplate.eligible_models.map((modelId) => (
                  <option key={modelId} value={modelId}>
                    {modelDisplayName(modelId, modelBackends)}
                  </option>
                ))}
              </select>
            </label>

            {activeRefMode &&
              ((activeRefMode.variants?.length ?? 0) > 0 ||
                activeRefMode.strength != null) && (
                <div className="workflow-editor__grid">
                  {(activeRefMode.variants?.length ?? 0) > 0 && (
                    <label className="workflow-field">
                      <span>{t("Reference variant")}</span>
                      <select
                        value={
                          activeRefMode.variants.includes(referenceVariant)
                            ? referenceVariant
                            : activeRefMode.variants[0]
                        }
                        onChange={(event) =>
                          setReferenceVariant(event.target.value)
                        }
                      >
                        {activeRefMode.variants.map((variant) => (
                          <option key={variant} value={variant}>
                            {activeRefMode.variant_text?.[variant]?.label ??
                              variant}
                          </option>
                        ))}
                      </select>
                    </label>
                  )}
                  {activeRefMode.strength != null && (
                    <label className="workflow-field">
                      <span>{t("Reference strength")}</span>
                      <input
                        type="number"
                        min={activeRefMode.strength[0]}
                        max={activeRefMode.strength[1]}
                        step={0.05}
                        value={referenceStrength || "1.0"}
                        onChange={(event) =>
                          setReferenceStrength(event.target.value)
                        }
                      />
                    </label>
                  )}
                </div>
              )}

            {activeRefMode?.source_canvas && (
              <label className="workflow-check">
                <input
                  type="checkbox"
                  checked={useSourceSize}
                  onChange={(event) => setUseSourceSize(event.target.checked)}
                />
                <span>{t("Match source photo size")}</span>
              </label>
            )}

            {(!activeRefMode?.source_canvas || !useSourceSize) && (
              <div className="workflow-size-group">
                {sizes.length > 0 && (
                  <label className="workflow-field">
                    <span>{t("Canvas preset")}</span>
                    <select
                      value=""
                      onChange={(event) => {
                        const preset = sizes[Number(event.target.value)];
                        if (preset) {
                          setWidth(String(preset.width));
                          setHeight(String(preset.height));
                        }
                      }}
                    >
                      <option value="">{t("Custom dimensions")}</option>
                      {sizes.map((preset, index) => (
                        <option
                          key={`${preset.ratio}-${preset.width}x${preset.height}`}
                          value={String(index)}
                        >
                          {preset.label} ({preset.width}×{preset.height})
                        </option>
                      ))}
                    </select>
                  </label>
                )}
                <div className="workflow-editor__grid">
                  <label className="workflow-field">
                    <span>{t("Width")}</span>
                    <input
                      type="number"
                      min={outputSide?.min}
                      max={outputSide?.max}
                      step={16}
                      value={width}
                      onChange={(event) => setWidth(event.target.value)}
                    />
                  </label>
                  <label className="workflow-field">
                    <span>{t("Height")}</span>
                    <input
                      type="number"
                      min={outputSide?.min}
                      max={outputSide?.max}
                      step={16}
                      value={height}
                      onChange={(event) => setHeight(event.target.value)}
                    />
                  </label>
                </div>
              </div>
            )}

            <div className="workflow-editor__grid">
              <label className="workflow-field">
                <span>{t("Seed strategy")}</span>
                <select
                  value={seedStrategy}
                  onChange={(event) =>
                    setSeedStrategy(event.target.value as WorkflowSeedStrategy)
                  }
                >
                  <option value="incremental">{t("Incremental")}</option>
                  <option value="random">{t("Random")}</option>
                  <option value="fixed">{t("Fixed")}</option>
                </select>
              </label>
              <label className="workflow-field">
                <span>{t("Base seed")}</span>
                <input
                  type="number"
                  min={0}
                  value={baseSeed}
                  placeholder={t("Auto")}
                  onChange={(event) => setBaseSeed(event.target.value)}
                />
              </label>
            </div>

            {(selectedBackend?.backend_params ?? []).length > 0 && (
              <div className="workflow-toggles">
                {(selectedBackend?.backend_params ?? []).map((paramId) => (
                  <label key={paramId} className="workflow-check">
                    <input
                      type="checkbox"
                      checked={Boolean(toggles[paramId])}
                      onChange={(event) =>
                        setToggles((prev) => ({
                          ...prev,
                          [paramId]: event.target.checked,
                        }))
                      }
                    />
                    <span>
                      {serviceLabel(toggleLabels[paramId] ?? paramId, locale, t)}
                    </span>
                  </label>
                ))}
              </div>
            )}

            <div className="workflow-toggles">
              <label className="workflow-check">
                <input
                  type="checkbox"
                  checked={seedvr2Enabled}
                  onChange={(event) => setSeedvr2Enabled(event.target.checked)}
                />
                <span>{t("SeedVR2 4K upscale")}</span>
              </label>
              <label className="workflow-check">
                <input
                  type="checkbox"
                  checked={tonalBalanceEnabled}
                  onChange={(event) =>
                    setTonalBalanceEnabled(event.target.checked)
                  }
                />
                <span>{t("Tonal balance")}</span>
              </label>
            </div>

            {submitError && (
              <p className="workflow-inline-error" role="alert">
                {submitError}
              </p>
            )}

            <button
              type="button"
              className="button button--primary workflow-launch-btn"
              disabled={
                submitting ||
                previewLoading ||
                Boolean(previewError) ||
                !selectedModel ||
                (preview?.item_count ?? estimatedItems) === 0
              }
              onClick={handleLaunch}
            >
              <Play size={15} aria-hidden="true" />
              <span>
                {submitting
                  ? t("Launching…")
                  : t("Launch {count} jobs", {
                      count: preview?.item_count ?? estimatedItems,
                    })}
              </span>
            </button>
          </aside>
        </section>
      )}

      {selectedTemplate && galleryPickerSlot && (
        <GalleryPickerModal
          open={true}
          kind={uploadKindForSlot(galleryPickerSlot, activeRefMode)}
          multiple={galleryPickerSlot.multiple}
          maxSelect={
            galleryPickerSlot.multiple
              ? Math.max(
                  1,
                  galleryPickerSlot.max_items -
                    (slotBindings[galleryPickerSlot.key]?.length ?? 0),
                )
              : 1
          }
          slotTitle={slotLabel(galleryPickerSlot, locale)}
          onClose={() => setGalleryPickerSlot(null)}
          onImported={(references) => {
            for (const ref of references) {
              onReferenceUploaded(ref);
            }
            const newIds = references.map((ref) => ref.id);
            setSlotBindings((prev) => ({
              ...prev,
              [galleryPickerSlot.key]: galleryPickerSlot.multiple
                ? [
                    ...(prev[galleryPickerSlot.key] ?? []),
                    ...newIds,
                  ].slice(0, galleryPickerSlot.max_items)
                : newIds.slice(0, 1),
            }));
          }}
        />
      )}

      {selectedTemplate && maskPainterSlot && (
        <MaskPainterModal
          open={true}
          sourceRefId={firstSourceRefForMask}
          onClose={() => setMaskPainterSlot(null)}
          onSaved={(reference) => {
            onReferenceUploaded(reference);
            setSlotBindings((prev) => ({
              ...prev,
              [maskPainterSlot.key]: [reference.id],
            }));
          }}
        />
      )}
    </div>
  );
}
