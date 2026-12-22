import type {
  EnhancementSettings,
  JobSubmission,
  RecipeSettings,
  IdentityReference,
  StructureControlMode,
  StructureControlType,
  LoraSelection,
  OutputFormat,
  AccelerationMode,
  PerformanceMode,
  RestorationMode,
  VisualRelayMode,
  VariationMode,
  Sampler,
  Scheduler,
  ModelBackend,
} from "../../types/api";
import {
  DEFAULT_COMPOSER_STEPS,
  DEFAULT_VISUAL_RELAY_SOURCE_PREFIX,
  DEFAULT_VISUAL_RELAY_TARGET_PREFIX,
} from "./capabilities";

export interface GenerationFormValues {
  prompt: string;
  performanceMode: PerformanceMode;
  accelerationMode: AccelerationMode;
  variationMode: VariationMode;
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
  negativePrompt: string;
  cfg: string;
  sampler: "" | Sampler;
  scheduler: "" | Scheduler;
  negativeGuidanceStrength: string;
  negativeGuidanceSteps: string;
  anatomyReview: boolean;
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
  structureControlType: StructureControlType;
  structureControlMode: StructureControlMode;
  structureControlStrength: string;
  outputSubdir: string;
  outputFormat: OutputFormat;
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
  seedvr2Degrid: boolean;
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

export const DLSS5_BRIGHT_NATURAL_FORM = {
  dlss5Intensity: "0.5",
  dlss5Style: "0",
  dlss5Tone: "1.5",
  dlss5Structure: "1",
  dlss5Skin: "-1",
  dlss5AutoMask: true,
  dlss5Seed: "0",
};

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

export function expectedOutputSize(
  values: OutputSizeValues,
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
    if (!Number.isFinite(factor) || factor <= 0) return null;
    width = roundTiesToEven((width * factor) / 8) * 8;
    height = roundTiesToEven((height * factor) / 8) * 8;
  }
  if (values.modelUpscaleEnabled) {
    const target = Number(values.modelUpscaleResolution);
    if (!Number.isInteger(target) || target < 64 || target > 4096) return null;
    const scale = target / Math.max(width, height);
    width = Math.max(1, roundTiesToEven(width * scale));
    height = Math.max(1, roundTiesToEven(height * scale));
  }
  if (values.seedvr2Enabled) {
    const target = Number(values.seedvr2Resolution);
    const maximum = Number(values.seedvr2MaxResolution);
    if (
      !Number.isFinite(target) ||
      !Number.isFinite(maximum) ||
      target <= 0 ||
      maximum <= 0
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
    width -= width % 16;
    height -= height % 16;
  }
  return { width, height };
}

export type GenerationField =
  | keyof GenerationFormValues
  | "dimensions"
  | "identity"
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
  identityEnabled?: boolean;
  identity?: {
    subject: IdentityReference | null;
    scene: IdentityReference | null;
  };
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
    lastRelayMode: Exclude<VisualRelayMode, "off">;
  };
}

export type GenerationErrors = Partial<Record<GenerationField, string>>;

export interface GenerationValidation {
  errors: GenerationErrors;
  payload: JobSubmission | null;
}

export interface GenerationValidationContext {
  backend?: ModelBackend;
  identityEnabled?: boolean;
  structureControlAvailable?: boolean;
  structureControlReference?: IdentityReference | null;
  styleReferenceAvailable?: boolean;
  styleReferenceEnabled?: boolean;
  styleReferences?: IdentityReference[];
  unavailableStyleReferenceIds?: ReadonlySet<string>;
  characterPaths?: ReadonlySet<string>;
  styleReferenceCompatiblePaths?: ReadonlySet<string>;
}

export interface GenerationSettingsValidation {
  errors: GenerationErrors;
  settings: RecipeSettings | null;
}

export interface GenerationRemix {
  source: string;
  values: Partial<GenerationFormValues>;
  identity?: {
    subject: IdentityReference;
    scene: IdentityReference | null;
  };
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

export const INITIAL_GENERATION_FORM: GenerationFormValues = {
  prompt: "",
  performanceMode: "standard",
  accelerationMode: "standard",
  variationMode: "stable",
  workflow: "standard",
  width: "",
  height: "",
  steps: String(DEFAULT_COMPOSER_STEPS),
  seed: "random",
  model: "",
  decodeVae: "",
  vaeDegrid: true,
  magicPrompt: false,
  negativePrompt: "",
  cfg: "",
  sampler: "",
  scheduler: "",
  negativeGuidanceStrength: "",
  negativeGuidanceSteps: "",
  anatomyReview: false,
  finalCleanup: false,
  finalCleanupStrength: "0.4",
  restorationMode: "off",
  restorationStrength: "1",
  tonalBalance: false,
  promptStyle: "off",
  promptPrefix: "",
  visualRelayMode: "off",
  visualRelaySourcePreset: "editorial-caricature",
  visualRelaySourcePrefix: DEFAULT_VISUAL_RELAY_SOURCE_PREFIX,
  visualRelayTargetPreset: "cinematic-photo",
  visualRelayTargetPrefix: DEFAULT_VISUAL_RELAY_TARGET_PREFIX,
  structureControlType: "depth",
  structureControlMode: "fast",
  structureControlStrength: "1",
  outputSubdir: "",
  outputFormat: "jpg",
  loras: [],
  enhancementPreset: "seedvr2-blend",
  enhancementRevision: "1",
  tiledRedrawEnabled: false,
  tiledRedrawModel: "",
  tiledRedrawLoras: [],
  tiledRedrawUpscaleModel: "4x-UltraSharpV2_Lite.pth",
  tiledRedrawUpscaleBy: "2",
  tiledRedrawSteps: "2",
  tiledRedrawSampler: "euler",
  tiledRedrawScheduler: "simple",
  tiledRedrawDenoise: "0.1",
  tiledRedrawCfg: "1",
  tiledRedrawTraversal: "checkerboard",
  tiledRedrawSeed: "82616517812345",
  colorMatchEnabled: false,
  colorMatchMethod: "hm-mkl-hm",
  colorMatchStrength: "0.22",
  seedvr2Enabled: true,
  seedvr2Model: "seedvr2_ema_7b_fp16.safetensors",
  seedvr2Resolution: "4096",
  seedvr2MaxResolution: "4096",
  seedvr2ColorCorrection: "lab",
  seedvr2Seed: "1234567892",
  seedvr2Degrid: true,
  blendEnabled: true,
  blendUpscaleModel: "4x-UltraSharpV2_Lite.pth",
  blendRefinerModel: "",
  blendFactor: "0.4",
  blendMode: "normal",
  modelUpscaleEnabled: false,
  modelUpscaleModel: "4x-UltraSharpV2_Lite.pth",
  modelUpscaleResolution: "4096",
  dlss5Enabled: false,
  dlss5Position: "final",
  ...DLSS5_BRIGHT_NATURAL_FORM,
};

/** Model upscale and DLSS 5 as the initial form leaves them: off. */
export const INITIAL_OPTIONAL_STAGES: Pick<EnhancementSettings, "model_upscale" | "dlss5"> = {
  model_upscale: {
    enabled: INITIAL_GENERATION_FORM.modelUpscaleEnabled,
    model: INITIAL_GENERATION_FORM.modelUpscaleModel,
    resolution: Number(INITIAL_GENERATION_FORM.modelUpscaleResolution),
  },
  dlss5: {
    enabled: INITIAL_GENERATION_FORM.dlss5Enabled,
    position: INITIAL_GENERATION_FORM.dlss5Position,
    intensity: Number(INITIAL_GENERATION_FORM.dlss5Intensity),
    style: Number(INITIAL_GENERATION_FORM.dlss5Style),
    tone: Number(INITIAL_GENERATION_FORM.dlss5Tone),
    structure: Number(INITIAL_GENERATION_FORM.dlss5Structure),
    skin: Number(INITIAL_GENERATION_FORM.dlss5Skin),
    auto_mask: INITIAL_GENERATION_FORM.dlss5AutoMask,
    seed: Number(INITIAL_GENERATION_FORM.dlss5Seed),
  },
};

export function generationFormFromEnhancement(
  enhancement: EnhancementSettings,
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
  | "seedvr2Degrid"
  | "blendEnabled"
  | "blendUpscaleModel"
  | "blendRefinerModel"
  | "blendFactor"
  | "blendMode"
  | "modelUpscaleEnabled"
  | "modelUpscaleModel"
  | "modelUpscaleResolution"
  | "dlss5Enabled"
  | "dlss5Position"
  | "dlss5Intensity"
  | "dlss5Style"
  | "dlss5Tone"
  | "dlss5Structure"
  | "dlss5Skin"
  | "dlss5AutoMask"
  | "dlss5Seed"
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
    seedvr2Degrid: enhancement.seedvr2.degrid,
    blendEnabled: enhancement.blend.enabled,
    blendUpscaleModel: enhancement.blend.upscale_model,
    blendRefinerModel: enhancement.blend.refiner_model ?? "",
    blendFactor: String(enhancement.blend.factor),
    blendMode: enhancement.blend.mode,
    modelUpscaleEnabled: enhancement.model_upscale.enabled,
    modelUpscaleModel: enhancement.model_upscale.model,
    modelUpscaleResolution: String(enhancement.model_upscale.resolution),
    dlss5Enabled: enhancement.dlss5.enabled,
    dlss5Position: enhancement.dlss5.position,
    dlss5Intensity: String(enhancement.dlss5.intensity),
    dlss5Style: String(enhancement.dlss5.style),
    dlss5Tone: String(enhancement.dlss5.tone),
    dlss5Structure: String(enhancement.dlss5.structure),
    dlss5Skin: String(enhancement.dlss5.skin),
    dlss5AutoMask: enhancement.dlss5.auto_mask,
    dlss5Seed: String(enhancement.dlss5.seed),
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
