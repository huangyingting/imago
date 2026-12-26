import { CircleAlert, SlidersHorizontal, Sparkles } from "lucide-react";
import type {
  ActionDispatch,
  ClipboardEvent,
  Dispatch,
  RefObject,
  SetStateAction,
} from "react";

import {
  ImageDescriptionPanel,
  type ImageDescriptionSession,
} from "../../../components/ImageDescriptionPanel";
import { Chip, Notice } from "../../../components/ui";
import type { Locale } from "../../../i18n";
import { fileName } from "../../../lib/format";
import type {
  GenerationField,
  GenerationFormValues,
  PendingGenerationRemix,
} from "../../../lib/generation";
import { styleReferenceSettings } from "../../../lib/generation/references";
import type {
  ComposerChoiceOption,
  ComposerOptions,
  GenerationDefaults,
  IdentityReference,
  ModelBackend,
  ReferenceMode,
  StudioWorkflowDefinition,
  VisualRelayMode,
} from "../../../types/api";
import type { loraTriggerBuckets } from "../conditioning/catalog";
import { isActiveVisualRelayMode } from "../domain/presentation";
import type { PromptQueuePlan } from "../domain/promptQueue";
import type { StudioFormEvent } from "../state/studioFormReducer";
import type { ComposerTextParams } from "../text";
import { ComposerFooter } from "./ComposerFooter";
import { GuidanceCanvas, type GuidanceCanvasMode } from "./GuidanceCanvas";
import { PromptField } from "./PromptField";
import { WorkflowCanvas } from "./WorkflowCanvas";

type StructureControlModeChoice = NonNullable<
  ComposerOptions["structure_control"]
>["modes"][number];

type LoraTriggerBuckets = ReturnType<typeof loraTriggerBuckets>;

export interface StudioCanvasDockProps {
  c: (key: string, params?: ComposerTextParams) => string;
  locale: Locale;
  formRef: RefObject<HTMLFormElement | null>;
  initialRemix: PendingGenerationRemix | null;
  activeWorkflow: StudioWorkflowDefinition | null;
  options: ComposerOptions | null;
  defaults: GenerationDefaults | null;
  selectedBackend: ModelBackend | undefined;
  values: GenerationFormValues;
  latestValuesRef: RefObject<GenerationFormValues>;
  dispatchForm: ActionDispatch<[event: StudioFormEvent]>;
  setField: <K extends keyof GenerationFormValues>(
    field: K,
    value: GenerationFormValues[K],
  ) => void;
  touch: (field: GenerationField) => void;
  displayedError: (field: GenerationField) => string | undefined;

  // Guidance canvas
  guidanceCanvasMode: GuidanceCanvasMode;
  styleReferenceAvailable: boolean;
  styleReferences: IdentityReference[];
  styleReferenceUploadBusy: boolean;
  styleReferenceError: string | undefined;
  unavailableStyleReferenceIds: ReadonlySet<string>;
  applyGuidanceMode: (mode: GuidanceCanvasMode) => void;
  uploadStyleFile: (file: File, replaceIndex?: number) => Promise<void>;
  removeStyleReference: (index: number) => void;
  swapStyleReferences: () => void;
  setStyleReferencePreviewAvailable: (id: string, available: boolean) => void;

  structureReference: IdentityReference | null;
  structureUploadBusy: boolean;
  structureError: string | undefined;
  structureControlModes: StructureControlModeChoice[];
  uploadDepthFile: (file: File) => Promise<void>;
  removeStructureReference: () => void;

  visualRelayModes: ComposerChoiceOption<VisualRelayMode>[];
  generatedVisualRelayModes: ComposerChoiceOption<
    Exclude<VisualRelayMode, "off">
  >[];
  lastVisualRelayModeRef: RefObject<VisualRelayMode>;
  selectVisualRelayPreset: (
    kind: "source" | "target",
    presetId: string,
  ) => void;
  customizeVisualRelayPrefix: (
    kind: "source" | "target",
    value: string,
  ) => void;

  // Edit workflow canvas
  editReferenceMode: ReferenceMode | undefined;
  allEditRefs: string[];
  maxEditRefs: number;
  editUploadBusy: { source: boolean; mask: boolean };
  anyEditUploadBusy: boolean;
  uploadEdit: (files: FileList | null, target: "source" | "mask") => Promise<void>;
  insertEditTag: (tag: string) => void;
  removeEditRef: (index: number) => void;

  // Prompt & description
  promptExpanded: boolean;
  onTogglePromptExpanded: () => void;
  draftOnly: boolean;
  setDraftOnly: Dispatch<SetStateAction<boolean>>;
  queueEachLine: boolean;
  setLocalQueueEachLine: Dispatch<SetStateAction<boolean>>;
  onQueueEachLineChange?: (enabled: boolean) => void;
  promptError: string | undefined;
  promptQueue: PromptQueuePlan;
  promptQueueOverLimit: boolean;
  triggerBuckets: LoraTriggerBuckets;
  handlePromptPaste: (event: ClipboardEvent<HTMLTextAreaElement>) => void;
  pickStarter: (starter: string) => void;
  setAttempted: Dispatch<SetStateAction<boolean>>;
  setSubmitError: Dispatch<SetStateAction<string | null>>;
  setLoraTriggers: (
    path: string,
    triggers: string[],
    triggerDisabled?: boolean,
  ) => void;
  submitting: boolean;

  descriptionDialog: ImageDescriptionSession & { open: boolean };
  setDescriptionDialog: Dispatch<
    SetStateAction<ImageDescriptionSession & { open: boolean }>
  >;
  describeFile: (file: File) => Promise<void>;
  useImageDescription: () => void;

  // Status, errors & footer
  serviceWarning: string | null;
  configurationError: string | null;
  attempted: boolean;
  submitError: string | null;
  inspectorOpen: boolean;
  collapsedSummaryText: string;
  toggleInspector: () => void;
  repeatCount: 1 | 2 | 4 | 8;
  setRepeatCount: Dispatch<SetStateAction<1 | 2 | 4 | 8>>;
}

export function StudioCanvasDock({
  c,
  locale,
  formRef,
  initialRemix,
  activeWorkflow,
  options,
  defaults,
  selectedBackend,
  values,
  latestValuesRef,
  dispatchForm,
  setField,
  touch,
  displayedError,
  guidanceCanvasMode,
  styleReferenceAvailable,
  styleReferences,
  styleReferenceUploadBusy,
  styleReferenceError,
  unavailableStyleReferenceIds,
  applyGuidanceMode,
  uploadStyleFile,
  removeStyleReference,
  swapStyleReferences,
  setStyleReferencePreviewAvailable,
  structureReference,
  structureUploadBusy,
  structureError,
  structureControlModes,
  uploadDepthFile,
  removeStructureReference,
  visualRelayModes,
  generatedVisualRelayModes,
  lastVisualRelayModeRef,
  selectVisualRelayPreset,
  customizeVisualRelayPrefix,
  editReferenceMode,
  allEditRefs,
  maxEditRefs,
  editUploadBusy,
  anyEditUploadBusy,
  uploadEdit,
  insertEditTag,
  removeEditRef,
  promptExpanded,
  onTogglePromptExpanded,
  draftOnly,
  setDraftOnly,
  queueEachLine,
  setLocalQueueEachLine,
  onQueueEachLineChange,
  promptError,
  promptQueue,
  promptQueueOverLimit,
  triggerBuckets,
  handlePromptPaste,
  pickStarter,
  setAttempted,
  setSubmitError,
  setLoraTriggers,
  submitting,
  descriptionDialog,
  setDescriptionDialog,
  describeFile,
  useImageDescription,
  serviceWarning,
  configurationError,
  attempted,
  submitError,
  inspectorOpen,
  collapsedSummaryText,
  toggleInspector,
  repeatCount,
  setRepeatCount,
}: StudioCanvasDockProps) {
  const limits = options?.limits;
  const structureControlCapability = options?.structure_control;
  const styleReferenceCapability = options?.style_reference;
  const visualRelayPresets = options?.visual_relay_presets;
  const validation = promptQueue.validation;

  return (
    <section className="composer__canvas">
      <div className="composer__dock">
        {initialRemix && (
          <div className="composer__remix border-l-2 border-l-accent flex items-start gap-2.5 pt-1 pr-0 pb-1 pl-2.5 flex-none text-ink" role="status">
            <Sparkles className="flex-none mt-px text-accent-ink" size={17} aria-hidden="true" />
            <div className="grid gap-0.5 min-w-0">
              <strong className="u-truncate text-sm">
                {c("Remixing {name}", {
                  name: fileName(initialRemix.source),
                })}
              </strong>
            </div>
          </div>
        )}

        {activeWorkflow?.canvas === "guidance-references" && (
          <GuidanceCanvas
            mode={guidanceCanvasMode}
            styleAvailable={styleReferenceAvailable}
            styleSettings={styleReferenceSettings(selectedBackend)}
            depthAvailable={structureControlCapability?.available === true}
            relayAvailable={visualRelayModes.some(isActiveVisualRelayMode)}
            onModeChange={applyGuidanceMode}
            styleReferences={styleReferences}
            maxStyleReferences={styleReferenceCapability?.max_images ?? 0}
            unavailableStyleReferenceIds={unavailableStyleReferenceIds}
            styleUploadBusy={styleReferenceUploadBusy}
            styleError={styleReferenceError}
            onAddStyleReference={uploadStyleFile}
            onRemoveStyleReference={removeStyleReference}
            onSwapStyleReferences={swapStyleReferences}
            onStylePreviewAvailability={setStyleReferencePreviewAvailable}
            depthReference={structureReference}
            depthUploadBusy={structureUploadBusy}
            depthError={structureError}
            depthMode={values.structureControlMode}
            depthModes={structureControlModes}
            depthStrength={values.structureControlStrength}
            depthStrengthError={displayedError("structureControlStrength")}
            depthMinStrength={structureControlCapability?.min_strength}
            depthMaxStrength={structureControlCapability?.max_strength}
            onUploadDepthReference={(file) => void uploadDepthFile(file)}
            onRemoveDepthReference={removeStructureReference}
            onDepthModeChange={(mode) => setField("structureControlMode", mode)}
            onDepthStrengthChange={(value) =>
              setField("structureControlStrength", value)
            }
            relayMode={values.visualRelayMode}
            relayModes={generatedVisualRelayModes}
            sourcePreset={values.visualRelaySourcePreset}
            targetPreset={values.visualRelayTargetPreset}
            sourcePrefix={values.visualRelaySourcePrefix}
            targetPrefix={values.visualRelayTargetPrefix}
            sourcePrefixError={displayedError("visualRelaySourcePrefix")}
            targetPrefixError={displayedError("visualRelayTargetPrefix")}
            prefixMaxLength={limits?.max_visual_relay_prefix_length}
            sourcePresets={visualRelayPresets?.source ?? []}
            targetPresets={visualRelayPresets?.target ?? []}
            onRelayModeChange={(mode) => {
              lastVisualRelayModeRef.current = mode;
              setField("visualRelayMode", mode);
            }}
            onSourcePresetChange={(presetId) =>
              selectVisualRelayPreset("source", presetId)
            }
            onTargetPresetChange={(presetId) =>
              selectVisualRelayPreset("target", presetId)
            }
            onSourcePrefixChange={(val) =>
              customizeVisualRelayPrefix("source", val)
            }
            onTargetPrefixChange={(val) =>
              customizeVisualRelayPrefix("target", val)
            }
            onBlurSourcePrefix={() => touch("visualRelaySourcePrefix")}
            onBlurTargetPrefix={() => touch("visualRelayTargetPrefix")}
            text={c}
          />
        )}

        {values.editMode && (
          <WorkflowCanvas
            referenceMode={editReferenceMode}
            backend={selectedBackend}
            references={allEditRefs}
            maxReferences={maxEditRefs}
            uploadBusy={editUploadBusy.source}
            resolution={values.editResolution ?? ""}
            referenceResolution={limits?.reference_resolution}
            useSourceSize={Boolean(values.editUseSourceSize)}
            sourceError={
              displayedError("editSource") ?? displayedError("editReferences")
            }
            resolutionError={displayedError("editResolution")}
            maskError={displayedError("editMask")}
            strengthValue={values.editStrength}
            strengthError={displayedError("editStrength")}
            onUploadSource={(files) => void uploadEdit(files, "source")}
            onUploadMask={(files) => void uploadEdit(files, "mask")}
            onInsertTag={insertEditTag}
            onRemoveReference={removeEditRef}
            onResolutionChange={(value) => setField("editResolution", value)}
            onUseSourceSizeChange={(useSource) =>
              setField("editUseSourceSize", useSource)
            }
            onStrengthChange={(value) => setField("editStrength", value)}
            onAddTransparentPng={() => {
              const current = latestValuesRef.current.prompt.trim();
              const nextPrompt = /transparent|png|透明/i.test(current)
                ? current
                : current
                  ? `${current}, transparent background, output a PNG image`
                  : "transparent background, output a PNG image";
              dispatchForm({
                type: "patch-fields",
                values: {
                  prompt: nextPrompt,
                  ...(options && {
                    outputFormat: options.limits.alpha_output_format,
                  }),
                },
              });
            }}
            text={c}
          />
        )}

        <PromptField
          c={c}
          editReferenceMode={editReferenceMode}
          draftOnly={draftOnly}
          expanded={promptExpanded}
          handlePromptPaste={handlePromptPaste}
          locale={locale}
          onPickStarter={pickStarter}
          onQueueEachLineChange={onQueueEachLineChange}
          onQuickSubmit={() => formRef.current?.requestSubmit()}
          onToggleExpanded={onTogglePromptExpanded}
          options={options}
          promptError={promptError}
          promptQueue={promptQueue}
          promptQueueOverLimit={promptQueueOverLimit}
          queueEachLine={queueEachLine}
          setAttempted={setAttempted}
          setDraftOnly={setDraftOnly}
          setField={setField}
          setLocalQueueEachLine={setLocalQueueEachLine}
          setLoraTriggers={setLoraTriggers}
          setSubmitError={setSubmitError}
          submitting={submitting}
          touch={touch}
          triggerBuckets={triggerBuckets}
          values={values}
        />

        {descriptionDialog.open && (
          <ImageDescriptionPanel
            session={descriptionDialog}
            hasPrompt={Boolean(values.prompt.trim())}
            maxPromptLength={limits?.max_prompt_length}
            onClose={() => {
              setDescriptionDialog((current) => ({
                ...current,
                open: false,
              }));
              window.requestAnimationFrame(() => {
                formRef.current
                  ?.querySelector<HTMLButtonElement>(".button--describe")
                  ?.focus();
              });
            }}
            onFile={(file) => void describeFile(file)}
            onDescriptionChange={(description) =>
              setDescriptionDialog((current) => ({ ...current, description }))
            }
            onRetry={() => {
              if (descriptionDialog.file) {
                void describeFile(descriptionDialog.file);
              }
            }}
            onUse={useImageDescription}
          />
        )}

        {serviceWarning && (
          <p className="composer__service-note flex items-center gap-2 py-2.5 px-3 bg-amber-soft rounded-sm text-ink text-sm" role="status">
            <CircleAlert className="text-amber flex-none" size={15} aria-hidden="true" />
            {serviceWarning}
          </p>
        )}

        {configurationError ||
        (attempted && !validation.payload) ||
        submitError ? (
          <Notice
            tone="danger"
            role="alert"
            icon={<CircleAlert size={17} aria-hidden="true" />}
            className="composer__error-summary"
          >
            <span>
              {configurationError ??
                submitError ??
                Object.values(validation.errors)[0] ??
                c("Review the highlighted fields before generating.")}
            </span>
          </Notice>
        ) : null}

        {!inspectorOpen && collapsedSummaryText && (
          <Chip
            variant="surface"
            className="composer__summary-strip text-ink-soft self-start max-w-full py-[5px] px-2.5"
            icon={<SlidersHorizontal className="flex-none text-accent-ink" size={13} aria-hidden="true" />}
            onClick={toggleInspector}
            aria-controls="composer-inspector"
          >
            <span className="u-truncate min-w-0">
              {collapsedSummaryText}
            </span>
          </Chip>
        )}

        <ComposerFooter
          activeWorkflow={activeWorkflow}
          anyEditUploadBusy={anyEditUploadBusy}
          c={c}
          defaults={defaults}
          descriptionDialog={descriptionDialog}
          draftOnly={draftOnly}
          inspectorOpen={inspectorOpen}
          locale={locale}
          onToggleInspector={toggleInspector}
          promptQueue={promptQueue}
          promptQueueOverLimit={promptQueueOverLimit}
          queueEachLine={queueEachLine}
          repeatCount={repeatCount}
          setDescriptionDialog={setDescriptionDialog}
          setRepeatCount={setRepeatCount}
          structureUploadBusy={structureUploadBusy}
          styleReferenceUploadBusy={styleReferenceUploadBusy}
          submitting={submitting}
        />
      </div>
    </section>
  );
}
