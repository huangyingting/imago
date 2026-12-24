// Studio generation domain: backend capabilities, the form model, remix
// import from saved metadata and jobs, validation, and localized errors.
// Cross-module helpers stay internal; this lists the public surface.
export {
  resolveBackendCapabilities,
  composerWorkflow,
  clampSteps,
  stepPolicy,
  supportsLoras,
  loraCollectionsFor,
  lorasCarryOver,
  offersFinishStage,
  compatibleDecodeVae,
  type BackendCapabilities,
  type StepPolicy,
} from "./capabilities";
export {
  dlss5PresetForm,
  dlss5FormValues,
  expectedOutputSize,
  offeredPromptStyle,
  outputSizeRules,
  INITIAL_GENERATION_FORM,
  defaultRedrawFields,
  generationFormFromEnhancement,
  refinePresetFields,
  modelPresetFields,
  type GenerationFormValues,
  type GenerationField,
  type VisualGuidanceSource,
  type ActiveVisualGuidanceSource,
  type GenerationDraft,
  type GenerationErrors,
  type GenerationValidation,
  type GenerationValidationContext,
  type GenerationSettingsValidation,
  type GenerationRemix,
  type PendingGenerationRemix,
} from "./form";
export {
  compatibleVisualRelayMode,
  generationRemixFromMetadata,
  jobResubmission,
  generationRemixFromJob,
} from "./remix";
export {
  promptError,
  validateGenerationForm,
  validateGenerationSettings,
} from "./validation";
export {
  localizeGenerationErrors,
} from "./errors";
export {
  maskRole,
  panelImageLimit,
  panelImages,
  panelOrder,
  primaryRole,
  referenceMode,
  referenceModeForTask,
  secondaryRole,
} from "./references";
