import type {
  EnhancementSettings,
  JobSubmission,
  RecipeSettings,
  IdentityReference,
  StructureControlMode,
  LoraSelection,
  OutputFormat,
  AccelerationMode,
  RestorationMode,
  VisualRelayMode,
  Sampler,
  Scheduler,
  ModelBackend,
  ComposerLimits,
  ComposerOptions,
  Dlss5Preset,
  PromptStyleOption,
} from "../../types/api";
import { offersFinishStage } from "./capabilities";

export interface GenerationFormValues {
  prompt: string;
  accelerationMode: AccelerationMode;
  /** The selected model's workflow; every model offers "standard". */
  workflow: string;
  editSource?: string;
  editReferences?: string[];
  editMask?: string;
  editMode?: string;
  editStrength?: string;
  editResolution?: string;
  editUseSourceSize?: boolean;
  width: string;
  height: string;
  steps: string;
  seed: string;
  model: string;
  decodeVae?: string;
  vaeDegrid: boolean;
  magicPrompt: boolean;
  snapback: boolean;
  negativePrompt: string;
  cfg: string;
  sampler: "" | Sampler;
  scheduler: "" | Scheduler;
  negativeGuidanceStrength: string;
  negativeGuidanceSteps: string;
  promptAdherenceStrength: string;
  finalCleanup: boolean;
  finalCleanupStrength: string;
  restorationMode: RestorationMode;
  restorationStrength: string;
  tonalBalance: boolean;
  promptStyle: string;
  promptPrefix: string;
  visualRelayMode: VisualRelayMode;
  visualRelaySourcePreset: string;
  visualRelaySourcePrefix: string;
  visualRelayTargetPreset: string;
  visualRelayTargetPrefix: string;
  structureControlMode: StructureControlMode;
  structureControlStrength: string;
  outputSubdir: string;
  /** Empty until the service's defaults load. */
  outputFormat: "" | OutputFormat;
  loras: LoraSelection[];
  enhancementPreset: string;
  enhancementRevision: string;
  tiledRedrawEnabled: boolean;
  tiledRedrawModel: string;
  tiledRedrawLoras: LoraSelection[];
  tiledRedrawUpscaleModel: string;
  tiledRedrawUpscaleBy: string;
  tiledRedrawSteps: string;
  tiledRedrawSampler: string;
  tiledRedrawScheduler: string;
  tiledRedrawDenoise: string;
  tiledRedrawCfg: string;
  tiledRedrawTraversal: string;
  tiledRedrawSeed: string;
  colorMatchEnabled: boolean;
  colorMatchMethod: string;
  colorMatchStrength: string;
  seedvr2Enabled: boolean;
  seedvr2Model: string;
  seedvr2Resolution: string;
  seedvr2MaxResolution: string;
  seedvr2ColorCorrection: string;
  seedvr2Seed: string;
  blendEnabled: boolean;
  blendUpscaleModel: string;
  blendRefinerModel: string;
  blendFactor: string;
  blendMode: string;
  modelUpscaleEnabled: boolean;
  modelUpscaleModel: string;
  modelUpscaleResolution: string;
  dlss5Enabled: boolean;
  dlss5Position: string;
  dlss5Intensity: string;
  dlss5Style: string;
  dlss5Tone: string;
  dlss5Structure: string;
  dlss5Skin: string;
  dlss5AutoMask: boolean;
  dlss5Seed: string;
}

/** The DLSS 5 form fields of a published DLSS 5 preset, such as the
 * service's bright natural settings. */
export function dlss5PresetForm(preset: Dlss5Preset): Pick<
  GenerationFormValues,
  | "dlss5Intensity"
  | "dlss5Style"
  | "dlss5Tone"
  | "dlss5Structure"
  | "dlss5Skin"
  | "dlss5AutoMask"
  | "dlss5Seed"
> {
  return {
    dlss5Intensity: String(preset.intensity),
    dlss5Style: String(preset.style),
    dlss5Tone: String(preset.tone),
    dlss5Structure: String(preset.structure),
    dlss5Skin: String(preset.skin),
    dlss5AutoMask: preset.auto_mask,
    dlss5Seed: String(preset.seed),
  };
}

export function dlss5FormValues(values: GenerationFormValues) {
  return {
    dlss5Enabled: values.dlss5Enabled,
    dlss5Position: values.dlss5Position,
    dlss5Intensity: values.dlss5Intensity,
    dlss5Style: values.dlss5Style,
    dlss5Tone: values.dlss5Tone,
    dlss5Structure: values.dlss5Structure,
    dlss5Skin: values.dlss5Skin,
    dlss5AutoMask: values.dlss5AutoMask,
    dlss5Seed: values.dlss5Seed,
  };
}

interface OutputSizeValues {
  width: string | number;
  height: string | number;
  tiledRedrawEnabled: boolean;
  tiledRedrawUpscaleBy: string | number;
  seedvr2Enabled: boolean;
  seedvr2Resolution: string | number;
  seedvr2MaxResolution: string | number;
  modelUpscaleEnabled?: boolean;
  modelUpscaleResolution?: string | number;
}

function roundTiesToEven(value: number): number {
  const lower = Math.floor(value);
  const fraction = value - lower;
  if (fraction === 0.5) {
    return lower % 2 === 0 ? lower : lower + 1;
  }
  return Math.round(value);
}

/** The size rules the service publishes for the finishing stages: a redraw
 * scales to its model's ``redraw_multiple`` and SeedVR2 crops to
 * ``limits.enhancement.seedvr2.output_multiple``. Unknown until the service
 * describes them. */
export interface OutputSizeRules {
  redrawMultiple: number | undefined;
  seedvr2Multiple: number | undefined;
}

/** The output size rules of ``limits`` and the redraw model ``redrawBackend``. */
export function outputSizeRules(
  limits: ComposerLimits | undefined,
  redrawBackend: ModelBackend | undefined,
): OutputSizeRules {
  return {
    redrawMultiple: redrawBackend?.redraw_multiple,
    seedvr2Multiple: limits?.enhancement.seedvr2.output_multiple,
  };
}

/** The size the configured pipeline writes, as the service computes it;
 * null when a stage's settings or size rule are unknown. */
export function expectedOutputSize(
  values: OutputSizeValues,
  rules: OutputSizeRules,
): { width: number; height: number } | null {
  let width = Number(values.width);
  let height = Number(values.height);
  if (
    !Number.isFinite(width) ||
    !Number.isFinite(height) ||
    width <= 0 ||
    height <= 0
  ) {
    return null;
  }
  if (values.tiledRedrawEnabled) {
    const factor = Number(values.tiledRedrawUpscaleBy);
    const multiple = rules.redrawMultiple;
    if (!Number.isFinite(factor) || factor <= 0 || multiple === undefined) return null;
    width = Math.max(multiple, roundTiesToEven((width * factor) / multiple) * multiple);
    height = Math.max(multiple, roundTiesToEven((height * factor) / multiple) * multiple);
  }
  if (values.modelUpscaleEnabled) {
    const target = Number(values.modelUpscaleResolution);
    if (!Number.isInteger(target) || target <= 0) return null;
    const scale = target / Math.max(width, height);
    width = Math.max(1, roundTiesToEven(width * scale));
    height = Math.max(1, roundTiesToEven(height * scale));
  }
  if (values.seedvr2Enabled) {
    const target = Number(values.seedvr2Resolution);
    const maximum = Number(values.seedvr2MaxResolution);
    const multiple = rules.seedvr2Multiple;
    if (
      !Number.isFinite(target) ||
      !Number.isFinite(maximum) ||
      target <= 0 ||
      maximum <= 0 ||
      multiple === undefined
    ) {
      return null;
    }
    let scale = target / Math.min(width, height);
    if (Math.max(width, height) * scale > maximum) {
      scale = maximum / Math.max(width, height);
      width = roundTiesToEven(width * scale);
      height = roundTiesToEven(height * scale);
    } else if (width <= height) {
      height = Math.floor((target * height) / width);
      width = target;
    } else {
      width = Math.floor((target * width) / height);
      height = target;
    }
    width -= width % multiple;
    height -= height % multiple;
  }
  return { width, height };
}

export type GenerationField =
  | keyof GenerationFormValues
  | "dimensions"
  | "structureControl"
  | "styleReference";
export type VisualGuidanceSource = "off" | "generated" | "reference";
export type ActiveVisualGuidanceSource = Exclude<
  VisualGuidanceSource,
  "off"
>;
export interface GenerationDraft {
  values: Partial<GenerationFormValues>;
  recipeId: string;
  draftOnly?: boolean;
  structureControl?: {
    reference: IdentityReference | null;
  };
  styleReference?: {
    enabled: boolean;
    references: IdentityReference[];
  };
  visualGuidance?: {
    source: VisualGuidanceSource;
    lastSource: ActiveVisualGuidanceSource;
    /** The relay mode last used, or "" before any. */
    lastRelayMode: VisualRelayMode;
  };
}

export type GenerationErrors = Partial<Record<GenerationField, string>>;

export interface GenerationValidation {
  errors: GenerationErrors;
  payload: JobSubmission | null;
}

export interface GenerationValidationContext {
  backend?: ModelBackend;
  /** The tiled redraw model's description (the selected model's when the
   * redraw uses it). */
  redrawBackend?: ModelBackend;
  /** The service's request bounds; absent until its options load. */
  limits?: ComposerLimits;
  structureControlAvailable?: boolean;
  structureControlReference?: IdentityReference | null;
  styleReferenceAvailable?: boolean;
  /** The most Style Reference images the service accepts; absent until its
   * options load. */
  styleReferenceMaxImages?: number;
  styleReferenceEnabled?: boolean;
  styleReferences?: IdentityReference[];
  unavailableStyleReferenceIds?: ReadonlySet<string>;
  characterPaths?: ReadonlySet<string>;
  styleReferenceCompatiblePaths?: ReadonlySet<string>;
  /** The prompt styles the service offers; absent until its options load. */
  promptStyles?: readonly PromptStyleOption[];
}

/** The prompt style the Studio shows and sends: ``value`` when the service
 * offers it (or it is off or custom), else off. Before the options load the
 * value stands as it is. */
export function offeredPromptStyle(
  value: string,
  styles: readonly PromptStyleOption[] | undefined,
): string {
  if (!value) return "off";
  if (value === "off" || value === "custom" || !styles) return value;
  return styles.some((item) => item.id === value) ? value : "off";
}

export interface GenerationSettingsValidation {
  errors: GenerationErrors;
  settings: RecipeSettings | null;
}

export interface GenerationRemix {
  source: string;
  values: Partial<GenerationFormValues>;
  structureControl?: {
    reference: IdentityReference;
  };
  styleReference?: {
    enabled: boolean;
    references: IdentityReference[];
  };
}

export interface PendingGenerationRemix extends GenerationRemix {
  token: number;
}

/**
 * The form before the service's defaults load. Every value the service
 * supplies (the default recipe's params, enhancement and output, and the
 * selected model's presets) is empty or off until ``formFromDefaults`` fills
 * it, and the composer does not submit until then.
 */
export const INITIAL_GENERATION_FORM: GenerationFormValues = {
  prompt: "",
  accelerationMode: "standard",
  workflow: "standard",
  width: "",
  height: "",
  steps: "",
  seed: "",
  model: "",
  decodeVae: "",
  vaeDegrid: false,
  magicPrompt: false,
  snapback: false,
  negativePrompt: "",
  cfg: "",
  sampler: "",
  scheduler: "",
  negativeGuidanceStrength: "",
  negativeGuidanceSteps: "",
  promptAdherenceStrength: "0",
  finalCleanup: false,
  finalCleanupStrength: "",
  restorationMode: "off",
  restorationStrength: "",
  tonalBalance: false,
  promptStyle: "off",
  promptPrefix: "",
  visualRelayMode: "off",
  visualRelaySourcePreset: "custom",
  visualRelaySourcePrefix: "",
  visualRelayTargetPreset: "custom",
  visualRelayTargetPrefix: "",
  structureControlMode: "",
  structureControlStrength: "",
  outputSubdir: "",
  outputFormat: "",
  loras: [],
  enhancementPreset: "",
  enhancementRevision: "",
  tiledRedrawEnabled: false,
  tiledRedrawModel: "",
  tiledRedrawLoras: [],
  tiledRedrawUpscaleModel: "",
  tiledRedrawUpscaleBy: "",
  tiledRedrawSteps: "",
  tiledRedrawSampler: "",
  tiledRedrawScheduler: "",
  tiledRedrawDenoise: "",
  tiledRedrawCfg: "",
  tiledRedrawTraversal: "",
  tiledRedrawSeed: "",
  colorMatchEnabled: false,
  colorMatchMethod: "",
  colorMatchStrength: "",
  seedvr2Enabled: false,
  seedvr2Model: "",
  seedvr2Resolution: "",
  seedvr2MaxResolution: "",
  seedvr2ColorCorrection: "",
  seedvr2Seed: "",
  blendEnabled: false,
  blendUpscaleModel: "",
  blendRefinerModel: "",
  blendFactor: "",
  blendMode: "",
  modelUpscaleEnabled: false,
  modelUpscaleModel: "",
  modelUpscaleResolution: "",
  dlss5Enabled: false,
  dlss5Position: "",
  dlss5Intensity: "",
  dlss5Style: "",
  dlss5Tone: "",
  dlss5Structure: "",
  dlss5Skin: "",
  dlss5AutoMask: false,
  dlss5Seed: "",
};

/** The form fields of the tiled redraw, ColorMatch, SeedVR2 and blend stages
 * and of the preset they came from. */
export function upscaleFormFromEnhancement(
  enhancement: Omit<EnhancementSettings, "model_upscale" | "dlss5">,
): Pick<
  GenerationFormValues,
  | "enhancementPreset"
  | "enhancementRevision"
  | "tiledRedrawEnabled"
  | "tiledRedrawModel"
  | "tiledRedrawLoras"
  | "tiledRedrawUpscaleModel"
  | "tiledRedrawUpscaleBy"
  | "tiledRedrawSteps"
  | "tiledRedrawSampler"
  | "tiledRedrawScheduler"
  | "tiledRedrawDenoise"
  | "tiledRedrawCfg"
  | "tiledRedrawTraversal"
  | "tiledRedrawSeed"
  | "colorMatchEnabled"
  | "colorMatchMethod"
  | "colorMatchStrength"
  | "seedvr2Enabled"
  | "seedvr2Model"
  | "seedvr2Resolution"
  | "seedvr2MaxResolution"
  | "seedvr2ColorCorrection"
  | "seedvr2Seed"
  | "blendEnabled"
  | "blendUpscaleModel"
  | "blendRefinerModel"
  | "blendFactor"
  | "blendMode"
> {
  return {
    enhancementPreset: enhancement.preset,
    enhancementRevision: enhancement.revision === undefined
      ? ""
      : String(enhancement.revision),
    tiledRedrawEnabled: enhancement.tiled_redraw.enabled,
    tiledRedrawModel: enhancement.tiled_redraw.model ?? "",
    tiledRedrawLoras: (enhancement.tiled_redraw.loras ?? []).map((entry) => ({
      name: entry.name,
      strength: entry.strength,
      triggers: [...(entry.triggers ?? [])],
      ...(entry.trigger_disabled ? { trigger_disabled: true } : {}),
    })),
    tiledRedrawUpscaleModel: enhancement.tiled_redraw.upscale_model,
    tiledRedrawUpscaleBy: String(enhancement.tiled_redraw.upscale_by),
    tiledRedrawSteps: String(enhancement.tiled_redraw.steps),
    tiledRedrawSampler: enhancement.tiled_redraw.sampler,
    tiledRedrawScheduler: enhancement.tiled_redraw.scheduler,
    tiledRedrawDenoise: String(enhancement.tiled_redraw.denoise),
    tiledRedrawCfg: String(enhancement.tiled_redraw.cfg),
    tiledRedrawTraversal: enhancement.tiled_redraw.traversal,
    tiledRedrawSeed: String(enhancement.tiled_redraw.seed),
    colorMatchEnabled: enhancement.color_match.enabled,
    colorMatchMethod: enhancement.color_match.method,
    colorMatchStrength: String(enhancement.color_match.strength),
    seedvr2Enabled: enhancement.seedvr2.enabled,
    seedvr2Model: enhancement.seedvr2.model,
    seedvr2Resolution: String(enhancement.seedvr2.resolution),
    seedvr2MaxResolution: String(enhancement.seedvr2.max_resolution),
    seedvr2ColorCorrection: enhancement.seedvr2.color_correction,
    seedvr2Seed: String(enhancement.seedvr2.seed),
    blendEnabled: enhancement.blend.enabled,
    blendUpscaleModel: enhancement.blend.upscale_model,
    blendRefinerModel: enhancement.blend.refiner_model ?? "",
    blendFactor: String(enhancement.blend.factor),
    blendMode: enhancement.blend.mode,
  };
}

export function generationFormFromEnhancement(
  enhancement: EnhancementSettings,
) {
  return {
    ...upscaleFormFromEnhancement(enhancement),
    modelUpscaleEnabled: enhancement.model_upscale.enabled,
    modelUpscaleModel: enhancement.model_upscale.model,
    modelUpscaleResolution: String(enhancement.model_upscale.resolution),
    dlss5Enabled: enhancement.dlss5.enabled,
    dlss5Position: enhancement.dlss5.position,
    ...dlss5PresetForm(enhancement.dlss5),
  };
}

/** The base sampling fields of ``backend``'s published preset. */
export function modelPresetFields(
  backend: ModelBackend,
): Pick<GenerationFormValues, "steps" | "cfg" | "sampler" | "scheduler" | "promptAdherenceStrength"> {
  return {
    steps: String(backend.default_steps),
    cfg: String(backend.default_cfg),
    sampler: backend.default_sampler,
    scheduler: backend.default_scheduler,
    promptAdherenceStrength: String(backend.default_prompt_adherence_strength ?? 0),
  };
}

/** Refine form fields from ``backend``'s published refine preset for a
 * ``width`` x ``height`` base. The service applies the same preset when a
 * request leaves these settings out. */
export function refinePresetFields(
  backend: ModelBackend | undefined,
  width: string,
  height: string,
): Partial<GenerationFormValues> {
  const preset = backend?.refine_defaults;
  if (!preset) return {};
  const longestSide = Math.max(Number(width) || 0, Number(height) || 0);
  const upscaleBy = longestSide >= preset.large_canvas_threshold
    ? preset.large_canvas_upscale_by
    : preset.upscale_by;
  return {
    tiledRedrawSteps: String(preset.steps),
    tiledRedrawDenoise: String(preset.denoise),
    tiledRedrawCfg: String(preset.cfg),
    tiledRedrawSampler: preset.sampler,
    tiledRedrawScheduler: preset.scheduler,
    tiledRedrawUpscaleBy: String(upscaleBy),
    colorMatchEnabled: preset.color_match,
  };
}

/** The redraw model and refine settings for turning tiled redraw on without
 * a chosen model: the model's own refine defaults when it redraws itself,
 * else the first refinement model the service offers. */
export function defaultRedrawFields(
  backend: ModelBackend | undefined,
  options: ComposerOptions | null | undefined,
  width: string,
  height: string,
): Partial<GenerationFormValues> {
  if (offersFinishStage(backend, "tiled-redraw")) {
    return refinePresetFields(backend, width, height);
  }
  const picked = options?.enhancement.refinement_models?.[0];
  return picked
    ? { tiledRedrawModel: picked, ...refinePresetFields(options?.model_backends[picked], width, height) }
    : {};
}
