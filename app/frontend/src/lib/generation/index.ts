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
  MIN_COMPOSER_STEPS,
  MAX_COMPOSER_STEPS,
  DEFAULT_COMPOSER_STEPS,
  MAX_LORAS,
  MAX_LORA_STRENGTH,
  isFixedProtocol,
  resolveBackendCapabilities,
  composerWorkflow,
  clampSteps,
  SAMPLERS,
  SCHEDULERS,
  OUTPUT_FORMATS,
  VISUAL_RELAY_MODES,
  RESTORATION_MODES,
  type BackendCapabilities,
} from "./capabilities";
export {
  DLSS5_BRIGHT_NATURAL_FORM,
  dlss5FormValues,
  expectedOutputSize,
  INITIAL_GENERATION_FORM,
  INITIAL_OPTIONAL_STAGES,
  generationFormFromEnhancement,
  refinePresetFields,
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
  referenceModesForTask,
  secondaryRole,
} from "./references";
