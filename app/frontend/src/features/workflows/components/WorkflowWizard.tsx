import { ArrowLeft, Check } from "lucide-react";
import { useEffect } from "react";

import { Button, Chip } from "../../../components/ui";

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
    <div className="surface-stack gap-3.5">
      {step > 1 && selectedTemplate && (
        <div className="surface-row surface-row--between surface-row--wrap workflow-subbar gap-2.5 pb-2.5 border-b border-b-line">
          <div className="workflow-subbar__crumb inline-flex items-center gap-1.5 min-w-0 flex-wrap">
            <Button
              variant="secondary"
              size="small"
              icon={<ArrowLeft size={14} aria-hidden="true" />}
              onClick={() => setStep(1)}
            >
              <span>{t("Templates wizard")}</span>
            </Button>
            <span className="text-muted text-xs" aria-hidden="true">/</span>
            <strong className="u-truncate text-base font-semibold text-ink">
              {templateTitle(selectedTemplate, locale)}
            </strong>
          </div>
          <nav
            className="flex gap-1.5 flex-wrap"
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
                <Chip
                  key={item.id}
                  variant="surface"
                  className={`gap-1.5 py-[5px] px-2.5 disabled:opacity-55 disabled:cursor-not-allowed ${active ? "is-active" : ""} ${completed ? "text-ink" : "text-muted"}`.trim()}
                  disabled={!clickable}
                  aria-current={active ? "step" : undefined}
                  onClick={() => clickable && setStep(item.id)}
                >
                  <span className={`size-4.5 rounded-full inline-flex items-center justify-center text-2xs font-mono ${active || completed ? "bg-accent-fill text-accent-contrast" : "bg-surface-2 text-ink-soft"}`}>
                    {completed ? <Check size={12} aria-hidden="true" /> : item.id}
                  </span>
                  <span>{item.label}</span>
                </Chip>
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
