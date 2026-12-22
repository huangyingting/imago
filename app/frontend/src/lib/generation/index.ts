// Studio generation domain: backend capabilities, the form model, remix
// import from saved metadata and jobs, validation, and localized errors.
// Cross-module helpers stay internal; this lists the public surface.
export {
  MAX_PROMPT_LENGTH,
  MAX_DIMENSION,
  MAX_PIXELS,
  MAX_VISUAL_RELAY_PIXELS,
  MIN_STRUCTURE_CONTROL_STRENGTH,
  MAX_STRUCTURE_CONTROL_STRENGTH,
  MAX_STEPS,
  MAX_UINT64,
  MAX_VISUAL_RELAY_PREFIX_LENGTH,
  DEFAULT_VISUAL_RELAY_SOURCE_PREFIX,
  DEFAULT_VISUAL_RELAY_TARGET_PREFIX,
  MAX_LORAS,
  MAX_LORA_STRENGTH,
  resolveBackendCapabilities,
  composerWorkflow,
  clampSteps,
  stepPolicy,
  supportsLoras,
  lorasCarryOver,
  offersFinishStage,
  compatibleDecodeVae,
  OUTPUT_FORMATS,
  RESTORATION_MODES,
  type BackendCapabilities,
  type StepPolicy,
} from "./capabilities";
export {
  DLSS5_BRIGHT_NATURAL_FORM,
  dlss5FormValues,
  expectedOutputSize,
  INITIAL_GENERATION_FORM,
  INITIAL_OPTIONAL_STAGES,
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
