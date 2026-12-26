import { ArrowLeft, Check } from "lucide-react";
import { useEffect } from "react";

import type {
  ComposerLimits,
  ComposerOptions,
  IdentityReference,
  ModelBackend,
  NumericRange,
  SizePresetOption,
  WorkflowRun,
  WorkflowRunSettings,
  WorkflowTemplate,
  WorkflowTemplateCategory,
  WorkflowTemplateDraft,
} from "../../../types/api";
import { slotLabel, templateTitle, uploadKindForSlot } from "../domain";
import { GalleryPickerModal } from "./GalleryPickerModal";
import { MaskPainterModal } from "./MaskPainterModal";
import { useWorkflowWizard } from "./useWorkflowWizard";
import { InputsStep } from "./WorkflowInputsStep";
import { ReviewStep } from "./WorkflowReviewStep";
import { TemplateStep } from "./WorkflowTemplateStep";

export interface WizardReusePayload {
  templateId: string;
  name: string;
  model?: string;
  slots: Record<string, string[]>;
  variables?: Record<string, string>;
  settings?: WorkflowRunSettings;
  token: number;
}

export interface WorkflowWizardProps {
  templates: WorkflowTemplate[];
  modelBackends: Record<string, ModelBackend>;
  sizes: SizePresetOption[];
  enhancementPresets?: ComposerOptions["enhancement"]["presets"];
  /** Bounds of a requested output side; null until the service lists them. */
  outputSide: Required<NumericRange> | null;
  /** Template categories in display order, as the service publishes them. */
  categories: Array<{ id: WorkflowTemplateCategory; label: string }>;
  /** Labels of the backend toggles a template may set. */
  toggleLabels: Record<string, string>;
  /** The edit canvas sizes the server offers; null until it lists them. */
  editResolution: ComposerLimits["edit_resolution"] | null;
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
  onStepChange?: (step: 1 | 2 | 3) => void;
  onNotify: (tone: "success" | "error" | "info", title: string, detail?: string) => void;
}



export function WorkflowWizard(props: WorkflowWizardProps) {
  const wizard = useWorkflowWizard(props);
  const {
    onReferenceUploaded,
    locale,
    t,
    step,
    setStep,
    slotBindings,
    setSlotBindings,
    recordReferenceQuality,
    galleryPickerSlot,
    setGalleryPickerSlot,
    maskPainterSlot,
    setMaskPainterSlot,
    selectedTemplate,
    activeRefMode,
    validationIssues,
    firstSourceRefForMask,
    steps,
  } = wizard;
  const { onStepChange } = props;

  useEffect(() => {
    onStepChange?.(step);
  }, [step, onStepChange]);

  return (
    <div className="surface-stack workflow-wizard">
      {step > 1 && selectedTemplate && (
        <div className="surface-row surface-row--between surface-row--wrap workflow-subbar">
          <div className="workflow-subbar__crumb">
            <button
              type="button"
              className="button button--secondary button--small"
              onClick={() => setStep(1)}
            >
              <ArrowLeft size={14} aria-hidden="true" />
              <span>{t("Templates wizard")}</span>
            </button>
            <span className="workflow-subbar__sep" aria-hidden="true">/</span>
            <strong className="u-truncate workflow-subbar__title">
              {templateTitle(selectedTemplate, locale)}
            </strong>
          </div>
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
                  className={`chip chip--surface workflow-step ${active ? "is-active" : ""} ${completed ? "is-done" : ""}`}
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
        </div>
      )}

      {step === 1 && <TemplateStep wizard={wizard} />}

      {step === 2 && selectedTemplate && <InputsStep wizard={wizard} template={selectedTemplate} />}

      {step === 3 && selectedTemplate && <ReviewStep wizard={wizard} template={selectedTemplate} />}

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
            recordReferenceQuality(references);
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
            recordReferenceQuality([reference]);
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
