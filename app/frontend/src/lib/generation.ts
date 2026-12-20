import type {
  EnhancementSettings,
  GenerationData,
  Job,
  JobSubmission,
  JobSubmitParams,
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
  MossWorkflow,
} from "../types/api";
import type { Locale } from "../i18n";

export const MAX_PROMPT_LENGTH = 32_768;
export const MAX_DIMENSION = 4_096;
export const MAX_PIXELS = 16_777_216;
export const MAX_VISUAL_RELAY_PIXELS = 4_300_000;
export const MIN_STRUCTURE_CONTROL_STRENGTH = 0.01;
export const MAX_STRUCTURE_CONTROL_STRENGTH = 2;
export const MAX_STEPS = 100;
export const MAX_UINT64 = 18_446_744_073_709_551_615n;
export const MAX_VISUAL_RELAY_PREFIX_LENGTH = 4_096;
export const DEFAULT_VISUAL_RELAY_SOURCE_PREFIX =
  "Flat 2D editorial satirical caricature, bold contours, deliberately " +
  "distorted faces and bodies, muted print colors, minimal shading.";
export const DEFAULT_VISUAL_RELAY_TARGET_PREFIX =
  "A realistic cinematic photograph of the same scene, preserving the exact " +
  "composition, character count, poses, gestures, expressions, framing, and " +
  "deliberately exaggerated proportions from the reference.";

/**
 * The composer offers a step slider rather than a number field, so it exposes
 * the band this pipeline is actually tuned for instead of the service's own
 * 1-100 safety limit.
 */
export const MIN_COMPOSER_STEPS = 6;
export const MAX_COMPOSER_STEPS = 12;
export const DEFAULT_COMPOSER_STEPS = 8;

export const MAX_LORAS = 16;
export const MAX_LORA_STRENGTH = 10;

export function isMossModel(model: string): boolean {
  return model === "moss_image_sft" || model.startsWith("moss_image/") || isMossDmdModel(model);
}

export function isMossDmdModel(model: string): boolean {
  return model === "moss_image_sft_dmd";
}

export interface BackendCapabilities {
  isMoss: boolean;
  isMossDmd: boolean;
  supportsRefine: boolean;
  supportsLoras: boolean;
  supportsCfg: boolean;
  supportsNegativeGuidance: boolean;
  supportsAnatomyReview: boolean;
  supportsDecodeVae: boolean;
  supportsVaeDegrid: boolean;
  supportsFast: boolean;
  supportsExplore: boolean;
  usesFullStepRange: boolean;
}

export function resolveBackendCapabilities(
  model: string,
  backend?: ModelBackend,
): BackendCapabilities {
  const isMoss = backend ? backend.family === "moss_image" : isMossModel(model);
  const isMossDmd = backend
    ? backend.family === "moss_image" && backend.variant === "dmd"
    : isMossDmdModel(model);
  return {
    isMoss,
    isMossDmd,
    supportsRefine: backend ? backend.tasks.includes("refine") : !isMoss,
    supportsLoras: backend ? backend.lora_formats.length > 0 : !isMoss,
    supportsCfg: backend ? backend.guidance_modes.includes("cfg") : !isMossDmd,
    supportsNegativeGuidance: backend
      ? backend.guidance_modes.includes("krea2_negative")
      : !isMoss,
    supportsAnatomyReview: backend
      ? backend.capabilities.includes("review.anatomy")
      : !isMoss,
    supportsDecodeVae: backend
      ? backend.backend_params.includes("decode_vae")
      : !isMoss,
    supportsVaeDegrid: backend
      ? backend.backend_params.includes("vae_degrid")
      : !isMoss,
    supportsFast: backend
      ? backend.capabilities.includes("denoise.fast-4")
      : !isMoss,
    supportsExplore: backend
      ? backend.capabilities.includes("denoise.explore-8")
      : !isMoss,
    usesFullStepRange: backend?.composer
      ? backend.composer.steps_max > MAX_COMPOSER_STEPS
      : backend
        ? !backend.capabilities.includes("denoise.fast-4")
        : isMoss,
  };
}

export function clampSteps(value: number, model = "", backend?: ModelBackend, scheduler?: Scheduler, workflow: MossWorkflow = "standard"): number {
  const policy = backend?.composer;
  const option = policy?.workflows.find((item) => item.id === workflow);
  if (option?.fixed_steps && option.steps != null) return option.steps;
  if (!backend && workflow === "two-pass") return 25;
  const fixed = policy ? policy.fixed_steps : backend ? backend.fixed_steps : isMossDmdModel(model) ? 8 : undefined;
  if (fixed != null) return fixed;
  const fullRange = policy ? policy.steps_max > MAX_COMPOSER_STEPS : backend
    ? !backend.capabilities.includes("denoise.fast-4")
    : isMossModel(model) || scheduler === "moss";
  if (!Number.isFinite(value)) {
    return option?.steps ?? backend?.default_steps ?? (fullRange ? 25 : DEFAULT_COMPOSER_STEPS);
  }
  return Math.min(
    policy?.steps_max ?? (fullRange ? MAX_STEPS : MAX_COMPOSER_STEPS),
    Math.max(policy?.steps_min ?? (fullRange ? 1 : MIN_COMPOSER_STEPS), Math.round(value)),
  );
}

export const SAMPLERS: readonly Sampler[] = [
  "dpm_2_ancestral",
  "dpmpp_2s_ancestral",
  "dpmpp_sde_gpu",
  "er_sde",
  "euler",
  "euler_ancestral",
  "exp_heun_2_x0",
  "heun",
  "heunpp2",
  "res_multistep",
  "sa_solver_pece",
];

export const SCHEDULERS: readonly Scheduler[] = [
  "beta",
  "normal",
  "sgm_uniform",
  "simple",
  "moss",
];
export const OUTPUT_FORMATS: readonly OutputFormat[] = [
  "png",
  "jpg",
  "webp",
];
export const VISUAL_RELAY_MODES: readonly VisualRelayMode[] = [
  "off",
  "fast",
  "fidelity",
];
export const RESTORATION_MODES: readonly RestorationMode[] = [
  "off",
  "smart-sharpen",
  "scunet-real-psnr",
  "scunet-real-gan",
  "dncnn-color-blind",
];

export interface GenerationFormValues {
  prompt: string;
  performanceMode: PerformanceMode;
  accelerationMode: AccelerationMode;
  variationMode: VariationMode;
  mossWorkflow: MossWorkflow;
  workflow?: string;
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

const DLSS5_LEGACY_FORM = {
  ...DLSS5_BRIGHT_NATURAL_FORM,
  dlss5Position: "final",
  dlss5Intensity: "1",
  dlss5Tone: "1",
  dlss5Seed: "generation",
};

export function restoreLegacyDlss5Draft(
  values: Partial<GenerationFormValues>,
): Partial<GenerationFormValues> {
  if (
    values.dlss5Position === undefined &&
    Object.keys(values).some((field) => field.startsWith("dlss5"))
  ) {
    values = { ...values, dlss5Position: "final" };
  }
  if (values.enhancementPreset === "model-upscale-dlss5") {
    values = { ...values, enhancementPreset: "model-upscale", enhancementRevision: "1" };
  }
  if (
    (values.dlss5Enabled !== undefined || values.dlss5Intensity !== undefined) &&
    values.dlss5Style === undefined && values.dlss5Tone === undefined &&
    values.dlss5Structure === undefined && values.dlss5Skin === undefined &&
    values.dlss5AutoMask === undefined && values.dlss5Seed === undefined
  ) {
    return { ...DLSS5_LEGACY_FORM, ...values };
  }
  return values;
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
  mossWorkflow: "standard",
  width: "",
  height: "",
  steps: String(DEFAULT_COMPOSER_STEPS),
  seed: "random",
  model: "",
  decodeVae: "",
  vaeDegrid: true,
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
    enhancementPreset: enhancement.preset === "model-upscale-dlss5"
      ? "model-upscale" : enhancement.preset,
    enhancementRevision: enhancement.preset === "model-upscale-dlss5"
      ? "1" : enhancement.revision === undefined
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
    seedvr2Degrid: enhancement.seedvr2.degrid ?? true,
    blendEnabled: enhancement.blend.enabled,
    blendUpscaleModel: enhancement.blend.upscale_model,
    blendRefinerModel: enhancement.blend.refiner_model ?? "",
    blendFactor: String(enhancement.blend.factor),
    blendMode: enhancement.blend.mode,
    modelUpscaleEnabled: enhancement.model_upscale?.enabled ?? false,
    modelUpscaleModel: enhancement.model_upscale?.model ??
      INITIAL_GENERATION_FORM.modelUpscaleModel,
    modelUpscaleResolution: String(enhancement.model_upscale?.resolution ?? 4096),
    dlss5Enabled: enhancement.dlss5?.enabled ?? false,
    dlss5Position: enhancement.dlss5?.position ?? "final",
    dlss5Intensity: String(enhancement.dlss5?.intensity ?? 0.5),
    dlss5Style: String(enhancement.dlss5?.style ?? 0),
    dlss5Tone: String(enhancement.dlss5?.tone ?? (enhancement.dlss5 ? 1 : 1.5)),
    dlss5Structure: String(enhancement.dlss5?.structure ?? 1),
    dlss5Skin: String(enhancement.dlss5?.skin ?? -1),
    dlss5AutoMask: enhancement.dlss5?.auto_mask ?? true,
    dlss5Seed: String(enhancement.dlss5?.seed ?? (enhancement.dlss5 ? "generation" : 0)),
  };
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function compatibleInteger(
  value: unknown,
  minimum: number,
  maximum: number,
): number | null {
  return typeof value === "number" &&
    Number.isSafeInteger(value) &&
    value >= minimum &&
    value <= maximum
    ? value
    : null;
}

function compatibleVisualRelayMode(
  value: unknown,
): VisualRelayMode | null {
  return typeof value === "string" &&
      (VISUAL_RELAY_MODES as readonly string[]).includes(value)
    ? value as VisualRelayMode
    : null;
}

function compatibleVisualRelayPrefix(value: unknown): string | null {
  return typeof value === "string" &&
      value.length <= MAX_VISUAL_RELAY_PREFIX_LENGTH
    ? value
    : null;
}

function compatibleSeed(value: unknown): string | null {
  if (
    typeof value === "number" &&
    Number.isSafeInteger(value) &&
    value >= 0
  ) {
    return String(value);
  }
  if (typeof value !== "string" || !/^\d+$/.test(value)) {
    return null;
  }
  try {
    return BigInt(value) <= MAX_UINT64 ? value : null;
  } catch {
    return null;
  }
}

function compatibleModel(value: unknown, maxParts = 2): string | null {
  if (typeof value !== "string") {
    return null;
  }
  const model = value.trim();
  const parts = model.split("/");
  return model &&
    model.length <= 255 &&
    model !== "." &&
    model !== ".." &&
    !model.includes("\\") &&
    parts.length <= maxParts &&
    parts.every((part) => Boolean(part) && part !== "." && part !== "..")
    ? model
    : null;
}

function managedReferenceFromId(value: unknown): IdentityReference | null {
  if (typeof value !== "string" || !/^[0-9a-f]{32}$/.test(value)) {
    return null;
  }
  return {
    id: value,
    url: `/v1/identity-references/${value}`,
    thumbnail_url: `/v1/identity-references/${value}/thumbnail`,
  };
}

function compatibleLoras(value: unknown): LoraSelection[] | null {
  if (
    !Array.isArray(value) ||
    !value.every(
      (entry: unknown): entry is LoraSelection =>
        isRecord(entry) &&
        typeof entry.name === "string" &&
        typeof entry.strength === "number" &&
        Array.isArray(entry.triggers) &&
        entry.triggers.every((trigger) => typeof trigger === "string") &&
        (entry.trigger_disabled === undefined ||
          typeof entry.trigger_disabled === "boolean") &&
        !(entry.trigger_disabled && entry.triggers.length > 0),
    )
  ) {
    return null;
  }
  return validateLoras(value, {});
}

function normalizeImportedVisualRelayCompatibility(
  values: Partial<GenerationFormValues>,
): Partial<GenerationFormValues> {
  if (
    values.visualRelayMode === undefined ||
    values.visualRelayMode === "off"
  ) {
    return values;
  }
  const normalized: Partial<GenerationFormValues> = {
    ...values,
    cfg: "1",
    negativeGuidanceStrength: "0",
    anatomyReview: false,
  };
  if (
    Number(normalized.width) * Number(normalized.height) >
    MAX_VISUAL_RELAY_PIXELS
  ) {
    delete normalized.width;
    delete normalized.height;
  }
  if (values.tiledRedrawEnabled) {
    normalized.enhancementPreset = "custom";
    normalized.enhancementRevision = "";
    normalized.tiledRedrawEnabled = false;
    normalized.colorMatchEnabled = false;
  }
  return normalized;
}

/**
 * Converts portable image metadata into safe composer overrides.
 *
 * Unknown or unsupported settings are deliberately omitted so portable image
 * metadata can never leave the current composer in an invalid state.
 */
export function generationRemixFromMetadata(
  data: GenerationData,
  source: string,
): GenerationRemix | null {
  const prompt = isRecord(data.prompt) ? data.prompt : null;
  const base = isRecord(data.base) ? data.base : null;
  const models = isRecord(data.models) ? data.models : null;
  const executionPlan = isRecord(data.execution_plan)
    ? data.execution_plan
    : null;
  const planIntent = isRecord(executionPlan?.intent)
    ? executionPlan.intent
    : null;
  const positive =
    typeof prompt?.user === "string"
      ? prompt.user.trim()
      : typeof prompt?.positive === "string"
        ? prompt.positive.trim()
        : "";
  if (!positive || positive.length > MAX_PROMPT_LENGTH) {
    return null;
  }

  const values: Partial<GenerationFormValues> = {
    prompt: positive,
    mossWorkflow: isRecord(base?.moss_image) && (base.moss_image.workflow === "two-pass" || base.moss_image.workflow === "fast")
      ? (base.moss_image.workflow as MossWorkflow)
      : "standard",
    modelUpscaleEnabled: false,
    dlss5Enabled: false,
    dlss5Position: "final",
    // Experimental anatomy screening must never be re-enabled implicitly by
    // historical metadata.
    anatomyReview: false,
    finalCleanup: false,
    finalCleanupStrength: "0.4",
    restorationMode: "off",
    restorationStrength: "1",
    tonalBalance: false,
    promptStyle: isRecord(prompt) && typeof prompt.style === "string" ? prompt.style : "off",
    promptPrefix: isRecord(prompt) && typeof prompt.prefix === "string" ? prompt.prefix : "",
    visualRelayMode: "off",
  };
  if (
    planIntent?.performance === "standard" ||
    planIntent?.performance === "fast"
  ) {
    values.performanceMode = planIntent.performance;
  }
  if (
    base?.acceleration_mode === "standard" ||
    base?.acceleration_mode === "turbo"
  ) {
    values.accelerationMode = base.acceleration_mode;
  }
  if (
    planIntent?.variation === "stable" ||
    planIntent?.variation === "explore"
  ) {
    values.variationMode = planIntent.variation;
  }
  if (
    typeof prompt?.negative === "string" &&
    prompt.negative.length <= MAX_PROMPT_LENGTH
  ) {
    values.negativePrompt = prompt.negative;
  }

  const width = compatibleInteger(base?.width, 1, MAX_DIMENSION);
  const height = compatibleInteger(base?.height, 1, MAX_DIMENSION);
  if (
    width !== null &&
    height !== null &&
    width % 8 === 0 &&
    height % 8 === 0 &&
    width * height <= MAX_PIXELS
  ) {
    values.width = String(width);
    values.height = String(height);
  }

  const model = compatibleModel(models?.diffusion);
  if (model !== null) {
    values.model = model;
  }
  const metadataPlan = isRecord(data.execution_plan) ? data.execution_plan : null;
  const metadataRender = isRecord(metadataPlan?.render) ? metadataPlan.render : null;
  const metadataFoundation = isRecord(metadataRender?.foundation) ? metadataRender.foundation : null;
  const metadataBackend = typeof metadataFoundation?.backend === "string"
    ? metadataFoundation.backend
    : typeof metadataFoundation?.backend_id === "string"
      ? metadataFoundation.backend_id
      : null;
  const usesFullStepMetadata = metadataBackend !== null
    ? metadataBackend !== "krea2"
    : isMossModel(model ?? "") || base?.scheduler === "moss" || values.mossWorkflow === "two-pass" || values.mossWorkflow === "fast" || /moss|z_image/i.test(model ?? "");

  const steps = compatibleInteger(base?.steps, 1, MAX_STEPS);
  if (steps !== null) {
    values.steps = String(
      usesFullStepMetadata
        ? steps
        : clampSteps(
            steps, model ?? "", undefined,
            base?.scheduler === "moss" ? "moss" : undefined,
            values.mossWorkflow,
          ),
    );
  }
  const seed = compatibleSeed(base?.seed);
  if (seed !== null) {
    values.seed = seed;
  }
  if (
    typeof base?.cfg === "number" &&
    Number.isFinite(base.cfg) &&
    base.cfg > 0
  ) {
    values.cfg = String(base.cfg);
  }
  if ((SAMPLERS as readonly unknown[]).includes(base?.sampler)) {
    values.sampler = base?.sampler as Sampler;
  }
  if ((SCHEDULERS as readonly unknown[]).includes(base?.scheduler)) {
    values.scheduler = base?.scheduler as Scheduler;
  }

  const decodeVae = compatibleModel(models?.decode_vae);
  if (
    decodeVae !== null &&
    (
      !usesFullStepMetadata ||
      (decodeVae.toLowerCase().startsWith("flux2-vae") && decodeVae.toLowerCase().endsWith(".safetensors"))
    )
  ) {
    values.decodeVae = decodeVae;
  }
  if (typeof base?.vae_degrid === "boolean") {
    values.vaeDegrid = base.vae_degrid;
  }
  const loras = compatibleLoras(models?.loras);
  if (loras !== null) {
    values.loras = loras;
  }

  const stages = isRecord(data.stages) ? data.stages : null;
  const analysis = isRecord(data.analysis) ? data.analysis : null;
  const profile = isRecord(data.profile) ? data.profile : null;
  const visualRelay = isRecord(base?.visual_relay)
    ? base.visual_relay
    : null;
  const visualRelayMode =
    compatibleVisualRelayMode(visualRelay?.mode) ??
    compatibleVisualRelayMode(profile?.visual_relay_mode) ??
    compatibleVisualRelayMode(
      isRecord(stages?.visual_relay) ? stages.visual_relay.mode : undefined,
    ) ??
    compatibleVisualRelayMode(
      isRecord(analysis?.visual_relay)
        ? analysis.visual_relay.mode
        : undefined,
    );
  if (visualRelayMode !== null) {
    values.visualRelayMode = visualRelayMode;
  }
  const sourcePrefix = compatibleVisualRelayPrefix(
    visualRelay?.source_prefix,
  );
  if (sourcePrefix !== null) {
    values.visualRelaySourcePreset = "custom";
    values.visualRelaySourcePrefix = sourcePrefix;
  }
  const targetPrefix = compatibleVisualRelayPrefix(
    visualRelay?.target_prefix,
  );
  if (targetPrefix !== null) {
    values.visualRelayTargetPreset = "custom";
    values.visualRelayTargetPrefix = targetPrefix;
  }
  const tonalBalance = isRecord(stages?.tonal_balance)
    ? stages.tonal_balance
    : null;
  if (typeof tonalBalance?.enabled === "boolean") {
    values.tonalBalance = tonalBalance.enabled;
  }
  const finalCleanup = isRecord(stages?.final_cleanup)
    ? stages.final_cleanup
    : null;
  if (typeof finalCleanup?.enabled === "boolean") {
    values.finalCleanup = finalCleanup.enabled;
  }
  if (
    typeof finalCleanup?.strength === "number" &&
    Number.isFinite(finalCleanup.strength) &&
    finalCleanup.strength >= 0 &&
    finalCleanup.strength <= 1
  ) {
    values.finalCleanupStrength = String(finalCleanup.strength);
  }
  const restoration = isRecord(stages?.restoration)
    ? stages.restoration
    : null;
  if (
    typeof restoration?.mode === "string" &&
    RESTORATION_MODES.includes(restoration.mode as RestorationMode)
  ) {
    values.restorationMode = restoration.mode as RestorationMode;
  }
  if (
    typeof restoration?.strength === "number" &&
    Number.isFinite(restoration.strength) &&
    restoration.strength >= 0 &&
    restoration.strength <= 1
  ) {
    values.restorationStrength = String(restoration.strength);
  }
  const tiled = isRecord(stages?.tiled_redraw)
    ? stages.tiled_redraw
    : null;
  const color = isRecord(stages?.color_match)
    ? stages.color_match
    : null;
  const seedvr2 = isRecord(stages?.seedvr2) ? stages.seedvr2 : null;
  const blended = isRecord(stages?.blend) ? stages.blend : null;
  const tiledModel = compatibleModel(models?.tiled_redraw_upscaler);
  const seedvr2Model = compatibleModel(models?.seedvr2_dit);
  const blendModel = compatibleModel(models?.blend_upscaler);
  const refinerRaw = models?.blend_refiner;
  const refiner = refinerRaw === null ? null : compatibleModel(refinerRaw);
  const enhancementNumbers = [
    tiled?.upscale_by,
    tiled?.steps,
    tiled?.denoise,
    color?.strength,
    seedvr2?.resolution,
    seedvr2?.max_resolution,
    seedvr2?.seed,
    blended?.factor,
  ];
  if (
    tiled &&
    color &&
    seedvr2 &&
    blended &&
    tiledModel &&
    seedvr2Model &&
    blendModel &&
    (refinerRaw === null || refiner !== null) &&
    [tiled.enabled, color.enabled, seedvr2.enabled, blended.enabled].every(
      (entry) => typeof entry === "boolean",
    ) &&
    enhancementNumbers.every(
      (entry) => typeof entry === "number" && Number.isFinite(entry),
    ) &&
    [
      tiled.sampler,
      tiled.scheduler,
      tiled.traversal,
      color.method,
      seedvr2.color_correction,
      blended.mode,
    ].every((entry) => typeof entry === "string" && entry.length > 0) &&
    (
      typeof tiled.seed === "number" ||
      (typeof tiled.seed === "string" && /^\d+$/.test(tiled.seed))
    )
  ) {
    const preset = typeof profile?.enhancement_preset === "string"
      ? profile.enhancement_preset
      : "custom";
    const revision = compatibleInteger(
      profile?.enhancement_revision,
      1,
      Number.MAX_SAFE_INTEGER,
    );
    const finishPlanStages = Array.isArray(metadataPlan?.finish) ? metadataPlan.finish : [];
    const plannedRedrawStage = finishPlanStages.find(
      (entry): entry is Record<string, unknown> => isRecord(entry) && entry.id === "tiled-redraw",
    );
    const tiledRefineModel = compatibleModel(tiled.model) ?? compatibleModel(plannedRedrawStage?.model);
    Object.assign(
      values,
      generationFormFromEnhancement({
        preset,
        ...(revision === null ? {} : { revision }),
        tiled_redraw: {
          enabled: tiled.enabled as boolean,
          model: tiledRefineModel,
          upscale_model: tiledModel,
          upscale_by: tiled.upscale_by as number,
          steps: tiled.steps as number,
          sampler: tiled.sampler as string,
          scheduler: tiled.scheduler as string,
          denoise: tiled.denoise as number,
          traversal: tiled.traversal as string,
          seed: tiled.seed as number | string,
        },
        color_match: {
          enabled: color.enabled as boolean,
          method: color.method as string,
          strength: color.strength as number,
        },
        seedvr2: {
          enabled: seedvr2.enabled as boolean,
          model: seedvr2Model,
          resolution: seedvr2.resolution as number,
          max_resolution: seedvr2.max_resolution as number,
          color_correction: seedvr2.color_correction as string,
          seed: seedvr2.seed as number,
          degrid: typeof seedvr2.degrid === "boolean" ? seedvr2.degrid : true,
        },
        blend: {
          enabled: blended.enabled as boolean,
          upscale_model: blendModel,
          refiner_model: refiner,
          factor: blended.factor as number,
          mode: blended.mode as string,
        },
      }),
    );
  }

  const modelUpscale = isRecord(stages?.model_upscale) ? stages.model_upscale : null;
  const directModel = compatibleModel(modelUpscale?.model);
  const directResolution = compatibleInteger(modelUpscale?.resolution, 64, 4096);
  if (
    typeof modelUpscale?.enabled === "boolean" &&
    directModel !== null &&
    directResolution !== null
  ) {
    values.modelUpscaleEnabled = modelUpscale.enabled;
    values.modelUpscaleModel = directModel;
    values.modelUpscaleResolution = String(directResolution);
  }
  const dlss5 = isRecord(stages?.dlss5) ? stages.dlss5 : null;
  if (
    typeof dlss5?.enabled === "boolean" &&
    typeof dlss5.intensity === "number" &&
    Number.isFinite(dlss5.intensity) &&
    dlss5.intensity >= 0 && dlss5.intensity <= 2
  ) {
    values.dlss5Enabled = dlss5.enabled;
    if (dlss5.position === "before-upscale" || dlss5.position === "final") {
      values.dlss5Position = dlss5.position;
    }
    values.dlss5Intensity = String(dlss5.intensity);
    const style = compatibleInteger(dlss5.style ?? 0, 0, 2);
    const configuredSeed = dlss5.configured_seed ?? "generation";
    const seed = configuredSeed === "generation"
      ? "generation"
      : compatibleInteger(configuredSeed, 0, 4_294_967_295);
    if (style !== null) values.dlss5Style = String(style);
    if (seed !== null) values.dlss5Seed = String(seed);
    for (const [key, field, minimum, fallback] of [
      ["tone", "dlss5Tone", 0, 1],
      ["structure", "dlss5Structure", 0, 1],
      ["skin", "dlss5Skin", -1, -1],
    ] as const) {
      const value = dlss5[key] ?? fallback;
      if (typeof value === "number" && Number.isFinite(value) && value >= minimum && value <= 2) {
        values[field] = String(value);
      }
    }
    if (typeof (dlss5.auto_mask ?? true) === "boolean") {
      values.dlss5AutoMask = dlss5.auto_mask !== false;
    }
  }

  const guidance = isRecord(base?.negative_guidance)
    ? base.negative_guidance
    : null;
  if (
    typeof guidance?.strength === "number" &&
    Number.isFinite(guidance.strength) &&
    guidance.strength >= 0 &&
    guidance.strength <= 1
  ) {
    values.negativeGuidanceStrength = String(guidance.strength);
  }
  const guidanceSteps = compatibleInteger(guidance?.steps, 1, MAX_STEPS);
  if (guidanceSteps !== null) {
    values.negativeGuidanceSteps = String(guidanceSteps);
  }

  const styleReferenceData = isRecord(base?.style_reference)
    ? base.style_reference
    : null;
  const styleReferenceRecords = Array.isArray(
    styleReferenceData?.references,
  )
    ? styleReferenceData.references
        .map((entry) =>
          isRecord(entry) ? managedReferenceFromId(entry.id) : null,
        )
        .filter(
          (entry): entry is IdentityReference => entry !== null,
        )
    : [];

  return {
    source,
    values: normalizeImportedVisualRelayCompatibility(values),
    ...(styleReferenceData?.enabled === true &&
    styleReferenceRecords.length >= 1 &&
    styleReferenceRecords.length <= 2
      ? {
          styleReference: {
            enabled: true,
            references: styleReferenceRecords,
          },
        }
      : {}),
  };
}

/**
 * Rebuilds a job's original submission so a failed render can be retried
 * with its original settings instead of being retyped.
 */
export function jobResubmission(job: Job): JobSubmission | null {
  const prompt = job.request.prompt.trim();
  if (!prompt || prompt.length > MAX_PROMPT_LENGTH) {
    return null;
  }
  const submission: JobSubmission = { prompt };
  if (job.draft) submission.draft = true;
  if (job.promote_job_id) submission.promote = job.promote_job_id;
  if (job.request.enhancement && !job.draft) {
    submission.enhancement = {
      model_upscale: {
        enabled: false,
        model: INITIAL_GENERATION_FORM.modelUpscaleModel,
        resolution: 4096,
      },
      ...structuredClone(job.request.enhancement),
      dlss5: {
        enabled: false, intensity: 1, style: 0, tone: 1,
        structure: 1, skin: -1, auto_mask: true, seed: "generation",
        ...job.request.enhancement.dlss5,
        position: job.request.enhancement.dlss5?.position ?? "final",
      },
    };
  }
  if (job.request.identity) {
    submission.identity = { ...job.request.identity };
  }
  if (job.request.control) {
    submission.control = { ...job.request.control };
  }
  if (job.request.edit) submission.edit = { ...job.request.edit };
  if (job.request.style_reference) {
    submission.style_reference = {
      images: [...job.request.style_reference.images],
    };
  }
  const requested = job.request.params;
  if (requested) {
    const { seed, ...rest } = requested;
    const params: JobSubmitParams = { ...rest };
    if (seed === "random") {
      params.seed = "random";
    } else if (typeof seed === "number" && Number.isSafeInteger(seed)) {
      params.seed = seed;
    } else if (typeof seed === "string" && /^\d+$/.test(seed)) {
      const exact = BigInt(seed);
      if (exact <= MAX_UINT64) {
        params.seed = exact;
      }
    }
    if (Object.keys(params).length > 0) {
      submission.params = params;
    }
  }
  const output = job.request.output;
  if (output?.subdir || output?.format) {
    submission.output = {
      subdir: output.subdir,
      ...(output.format ? { format: output.format } : {}),
    };
  }
  return submission;
}

/**
 * Loads a job back into the composer.
 *
 * The request is the reader's own input, so unlike image metadata it needs
 * no compatibility filtering beyond the seed, which may arrive as a string
 * when it exceeds the safe integer range.
 */
export function generationRemixFromJob(job: Job): GenerationRemix | null {
  const prompt = job.request.prompt.trim();
  if (!prompt || prompt.length > MAX_PROMPT_LENGTH) {
    return null;
  }
  const requested = job.request.params;
  const effective = job.effective?.params;
  const values: Partial<GenerationFormValues> = {
    prompt,
    performanceMode:
      requested?.performance_mode ?? effective?.performance_mode ?? "standard",
    accelerationMode:
      requested?.acceleration_mode ?? effective?.acceleration_mode ?? "standard",
    variationMode:
      requested?.variation_mode ?? effective?.variation_mode ?? "stable",
    mossWorkflow: requested?.moss_workflow ?? effective?.moss_workflow ?? "standard",
    workflow: requested?.workflow,
    editMode: job.request.edit?.mode,
    editSource: job.request.edit?.source,
    editReferences: job.request.edit?.references ? [...job.request.edit.references] : undefined,
    editMask: job.request.edit?.mask,
    editStrength: job.request.edit?.strength === undefined ? undefined : String(job.request.edit.strength),
    editResolution: job.request.edit?.resolution === undefined ? undefined : String(job.request.edit.resolution),
    editUseSourceSize: job.request.edit?.use_source_size,
    // Experimental anatomy screening must never be re-enabled implicitly.
    anatomyReview: false,
    finalCleanup: false,
    finalCleanupStrength: "0.4",
    restorationMode: "off",
    restorationStrength: "1",
    tonalBalance: false,
    promptStyle: requested?.prompt_style ?? effective?.prompt_style ?? "off",
    promptPrefix: requested?.prompt_prefix ?? effective?.prompt_prefix ?? "",
    visualRelayMode: "off",
  };
  const tonalBalance =
    requested?.tonal_balance ?? effective?.tonal_balance;
  if (typeof tonalBalance === "boolean") {
    values.tonalBalance = tonalBalance;
  }
  const finalCleanup =
    requested?.final_cleanup ?? effective?.final_cleanup;
  if (typeof finalCleanup === "boolean") {
    values.finalCleanup = finalCleanup;
  }
  const finalCleanupStrength =
    requested?.final_cleanup_strength ?? effective?.final_cleanup_strength;
  if (
    typeof finalCleanupStrength === "number" &&
    Number.isFinite(finalCleanupStrength) &&
    finalCleanupStrength >= 0 &&
    finalCleanupStrength <= 1
  ) {
    values.finalCleanupStrength = String(finalCleanupStrength);
  }
  const restorationMode =
    requested?.restoration_mode ?? effective?.restoration_mode;
  if (
    typeof restorationMode === "string" &&
    RESTORATION_MODES.includes(restorationMode as RestorationMode)
  ) {
    values.restorationMode = restorationMode as RestorationMode;
  }
  const restorationStrength =
    requested?.restoration_strength ?? effective?.restoration_strength;
  if (
    typeof restorationStrength === "number" &&
    Number.isFinite(restorationStrength) &&
    restorationStrength >= 0 &&
    restorationStrength <= 1
  ) {
    values.restorationStrength = String(restorationStrength);
  }
  const visualRelayMode = compatibleVisualRelayMode(
    requested?.visual_relay_mode ?? effective?.visual_relay_mode,
  );
  if (visualRelayMode !== null) {
    values.visualRelayMode = visualRelayMode;
  }
  const sourcePrefix = compatibleVisualRelayPrefix(
    requested?.visual_relay_source_prefix ??
      effective?.visual_relay_source_prefix,
  );
  if (sourcePrefix !== null) {
    values.visualRelaySourcePreset = "custom";
    values.visualRelaySourcePrefix = sourcePrefix;
  }
  const targetPrefix = compatibleVisualRelayPrefix(
    requested?.visual_relay_target_prefix ??
      effective?.visual_relay_target_prefix,
  );
  if (targetPrefix !== null) {
    values.visualRelayTargetPreset = "custom";
    values.visualRelayTargetPrefix = targetPrefix;
  }
  const enhancement = job.request.enhancement ?? job.effective?.enhancement;
  if (enhancement) {
    Object.assign(values, generationFormFromEnhancement(enhancement));
  }
  const negativePrompt = requested?.negative_prompt ??
    job.effective?.params.negative_prompt;
  if (typeof negativePrompt === "string" && negativePrompt.length <= MAX_PROMPT_LENGTH) {
    values.negativePrompt = negativePrompt;
  }
  const guidanceStrength = requested?.negative_guidance_strength ??
    job.effective?.params.negative_guidance_strength;
  if (
    typeof guidanceStrength === "number" &&
    Number.isFinite(guidanceStrength) &&
    guidanceStrength >= 0 &&
    guidanceStrength <= 1
  ) {
    values.negativeGuidanceStrength = String(guidanceStrength);
  }
  const guidanceSteps = compatibleInteger(
    requested?.negative_guidance_steps ?? job.effective?.params.negative_guidance_steps,
    1,
    MAX_STEPS,
  );
  if (guidanceSteps !== null) {
    values.negativeGuidanceSteps = String(guidanceSteps);
  }
  const width = compatibleInteger(
    requested?.width ?? effective?.width,
    1,
    MAX_DIMENSION,
  );
  const height = compatibleInteger(
    requested?.height ?? effective?.height,
    1,
    MAX_DIMENSION,
  );
  if (
    width !== null &&
    height !== null &&
    width % 8 === 0 &&
    height % 8 === 0 &&
    width * height <= MAX_PIXELS
  ) {
    values.width = String(width);
    values.height = String(height);
  }
  const model = compatibleModel(requested?.model ?? effective?.model);
  if (model !== null) {
    values.model = model;
  }
  const scheduler = requested?.scheduler ?? effective?.scheduler;
  const usesFullStepJob = job.program?.backend !== undefined
    ? job.program.backend !== "krea2"
    : isMossModel(model ?? "") || scheduler === "moss" || values.mossWorkflow === "two-pass" || values.mossWorkflow === "fast" || /moss|z_image/i.test(model ?? "");
  const steps = compatibleInteger(
    requested?.steps ?? effective?.steps,
    1,
    MAX_STEPS,
  );
  if (steps !== null) {
    values.steps = String(
      usesFullStepJob
        ? steps
        : clampSteps(
            steps, model ?? "", undefined,
            scheduler === "moss" ? "moss" : undefined,
            values.mossWorkflow,
          ),
    );
  }
  const seed = compatibleSeed(requested?.seed ?? effective?.seed);
  if (seed !== null) {
    values.seed = seed;
  }
  const cfg = requested?.cfg ?? job.effective?.params.cfg;
  if (typeof cfg === "number" && Number.isFinite(cfg) && cfg > 0) {
    values.cfg = String(cfg);
  }
  const sampler = requested?.sampler ?? effective?.sampler;
  if ((SAMPLERS as readonly unknown[]).includes(sampler)) {
    values.sampler = sampler as Sampler;
  }
  if ((SCHEDULERS as readonly unknown[]).includes(scheduler)) {
    values.scheduler = scheduler as Scheduler;
  }
  const decodeVae = compatibleModel(
    requested?.decode_vae ?? effective?.decode_vae,
  );
  if (
    decodeVae !== null &&
    (
      !usesFullStepJob ||
      (decodeVae.toLowerCase().startsWith("flux2-vae") && decodeVae.toLowerCase().endsWith(".safetensors"))
    )
  ) {
    values.decodeVae = decodeVae;
  }
  const vaeDegrid = requested?.vae_degrid ?? effective?.vae_degrid;
  if (typeof vaeDegrid === "boolean") {
    values.vaeDegrid = vaeDegrid;
  }
  const loras = compatibleLoras(requested?.loras ?? effective?.loras);
  if (loras !== null) {
    values.loras = loras;
  }
  const subdir = job.request.output?.subdir;
  if (typeof subdir === "string" && subdir) {
    values.outputSubdir = subdir;
  }
  const outputFormat =
    job.request.output?.format ?? job.effective?.output.format;
  if ((OUTPUT_FORMATS as readonly unknown[]).includes(outputFormat)) {
    values.outputFormat = outputFormat as OutputFormat;
  }
  const identity = job.request.identity;
  const control = job.request.control;
  const styleReferences = job.request.style_reference?.images
    .map(managedReferenceFromId)
    .filter(
      (reference): reference is IdentityReference => reference !== null,
    ) ?? [];
  if (
    control?.type === "depth" &&
    (control.mode === undefined ||
      control.mode === "fast" ||
      control.mode === "fidelity") &&
    Number.isFinite(control.strength) &&
    control.strength >= MIN_STRUCTURE_CONTROL_STRENGTH &&
    control.strength <= MAX_STRUCTURE_CONTROL_STRENGTH
  ) {
    values.structureControlType = control.type;
    values.structureControlMode = control.mode ?? "fast";
    values.structureControlStrength = String(control.strength);
  }
  return {
    source: `job ${job.id.slice(0, 8)}`,
    values: normalizeImportedVisualRelayCompatibility(values),
    identity: identity
      ? {
          subject: {
            id: identity.subject,
            url: `/v1/identity-references/${identity.subject}`,
          },
          scene: identity.scene
            ? {
                id: identity.scene,
                url: `/v1/identity-references/${identity.scene}`,
              }
            : null,
        }
      : undefined,
    structureControl: control
      ? {
          reference: {
            id: control.image,
            url: `/v1/identity-references/${control.image}`,
            thumbnail_url:
              `/v1/identity-references/${control.image}/thumbnail`,
          },
        }
      : undefined,
    styleReference:
      styleReferences.length >= 1 && styleReferences.length <= 2
        ? {
            enabled: true,
            references: styleReferences,
          }
        : undefined,
  };
}

function parseInteger(
  value: string,
  field: GenerationField,
  label: string,
  errors: GenerationErrors,
): number | null {
  if (!/^\d+$/.test(value.trim())) {
    errors[field] = `${label} must be a whole number.`;
    return null;
  }
  const parsed = Number(value);
  if (!Number.isSafeInteger(parsed)) {
    errors[field] = `${label} is too large.`;
    return null;
  }
  return parsed;
}

function parseFiniteNumber(
  value: string,
  field: GenerationField,
  label: string,
  errors: GenerationErrors,
): number | null {
  const parsed = Number(value);
  if (!value.trim() || !Number.isFinite(parsed)) {
    errors[field] = `${label} must be a finite number.`;
    return null;
  }
  return parsed;
}

function validateOutputSubdir(
  raw: string,
  errors: GenerationErrors,
): string | null {
  const value = raw.trim();
  if (!value) {
    return null;
  }
  if (value.length > 1_024) {
    errors.outputSubdir =
      "Output subdirectory must be at most 1,024 characters.";
  } else if (
    value.includes("\0") ||
    value.startsWith("/") ||
    value.includes("\\") ||
    /^[a-zA-Z]:/.test(value)
  ) {
    errors.outputSubdir = "Use a relative path with forward slashes.";
  } else {
    const parts = value.split("/").filter(Boolean);
    if (parts.some((part) => part === "..")) {
      errors.outputSubdir = "Output subdirectory cannot contain “..”.";
    } else if (parts.some((part) => part.startsWith("."))) {
      errors.outputSubdir =
        "Output subdirectory cannot contain hidden path components.";
    } else if (parts[0] === "comparisons") {
      errors.outputSubdir =
        "The comparisons directory is reserved for evaluations.";
    }
  }
  return errors.outputSubdir ? null : value;
}

function validateLoras(
  stack: LoraSelection[],
  errors: GenerationErrors,
): LoraSelection[] | null {
  if (stack.length > MAX_LORAS) {
    errors.loras = `Use at most ${MAX_LORAS} LoRAs.`;
    return null;
  }
  const seen = new Set<string>();
  for (const entry of stack) {
    const name = entry.name.trim();
    if (
      !name ||
      name.length > 255 ||
      name.includes("\\") ||
      name.startsWith("/") ||
      name.split("/").length > 3 ||
      name.split("/").some((part) => !part || part === "." || part === "..")
    ) {
      errors.loras = "Use a safe LoRA library identifier.";
      return null;
    }
    if (seen.has(name)) {
      errors.loras = `${name} is listed twice.`;
      return null;
    }
    seen.add(name);
    if (
      !Number.isFinite(entry.strength) ||
      Math.abs(entry.strength) > MAX_LORA_STRENGTH
    ) {
      errors.loras =
        `LoRA strength must be between -${MAX_LORA_STRENGTH} and ` +
        `${MAX_LORA_STRENGTH}.`;
      return null;
    }
    if (
      entry.trigger_disabled !== undefined &&
      typeof entry.trigger_disabled !== "boolean"
    ) {
      errors.loras = "LoRA trigger_disabled must be a boolean.";
      return null;
    }
    if (entry.trigger_disabled && entry.triggers.length > 0) {
      errors.loras =
        `${name} cannot disable automatic triggers and select a trigger.`;
      return null;
    }
    const triggers = new Set<string>();
    for (const trigger of entry.triggers) {
      const normalized = trigger.trim();
      if (!normalized || trigger.length > MAX_PROMPT_LENGTH) {
        errors.loras = "Use valid LoRA prompt triggers.";
        return null;
      }
      if (triggers.has(normalized)) {
        errors.loras = `${name} contains a duplicate prompt trigger.`;
        return null;
      }
      triggers.add(normalized);
    }
  }
  return stack.map((entry) => ({
    name: entry.name.trim(),
    strength: entry.strength,
    triggers: entry.triggers.map((trigger) => trigger.trim()),
    ...(entry.trigger_disabled ? { trigger_disabled: true } : {}),
  }));
}

function validateEnhancement(
  values: GenerationFormValues,
  errors: GenerationErrors,
): EnhancementSettings | null {
  const requiredText = (
    field: keyof GenerationFormValues,
    label: string,
  ): string | null => {
    const value = String(values[field]).trim();
    if (!value) {
      errors[field] = `${label} is required.`;
      return null;
    }
    return value;
  };
  const model = (
    field: keyof GenerationFormValues,
    label: string,
    optional = false,
  ): string | null => {
    const value = String(values[field]).trim();
    if (optional && !value) return null;
    const compatible = compatibleModel(value);
    if (compatible === null) {
      errors[field] = `${label} must be a model ID, not a path.`;
    }
    return compatible;
  };
  const number = (
    field: keyof GenerationFormValues,
    label: string,
    minimum: number,
    maximum?: number,
    integer = false,
  ): number | null => {
    const raw = String(values[field]);
    const parsed = integer
      ? parseInteger(raw, field, label, errors)
      : parseFiniteNumber(raw, field, label, errors);
    if (parsed === null) return null;
    if (parsed < minimum || (maximum !== undefined && parsed > maximum)) {
      errors[field] = maximum === undefined
        ? `${label} must be at least ${minimum}.`
        : `${label} must be between ${minimum} and ${maximum}.`;
      return null;
    }
    return parsed;
  };
  const seed = (
    field: keyof GenerationFormValues,
    label: string,
    maximum: bigint,
  ): string | null => {
    const raw = String(values[field]).trim();
    if (!/^\d+$/.test(raw)) {
      errors[field] = `${label} must be an unsigned integer.`;
      return null;
    }
    if (BigInt(raw) > maximum) {
      errors[field] = `${label} is too large.`;
      return null;
    }
    return raw;
  };

  const tiledModel = model(
    "tiledRedrawUpscaleModel",
    "Tiled redraw upscaler",
  );
  const tiledUpscale = number(
    "tiledRedrawUpscaleBy",
    "Tiled redraw scale",
    0.01,
  );
  const tiledSteps = number(
    "tiledRedrawSteps",
    "Tiled redraw steps",
    1,
    MAX_STEPS,
    true,
  );
  const tiledSampler = requiredText(
    "tiledRedrawSampler",
    "Tiled redraw sampler",
  );
  const tiledScheduler = requiredText(
    "tiledRedrawScheduler",
    "Tiled redraw scheduler",
  );
  const tiledDenoise = number(
    "tiledRedrawDenoise",
    "Tiled redraw denoise",
    0,
    1,
  );
  const tiledTraversal = requiredText(
    "tiledRedrawTraversal",
    "Tiled redraw traversal",
  );
  const tiledSeedRaw = values.tiledRedrawSeed.trim();
  const tiledSeed = tiledSeedRaw.toLowerCase() === "random"
    ? "random"
    : seed("tiledRedrawSeed", "Tiled redraw seed", MAX_UINT64);
  const colorMethod = requiredText(
    "colorMatchMethod",
    "ColorMatch method",
  );
  const colorStrength = number(
    "colorMatchStrength",
    "ColorMatch strength",
    0,
    1,
  );
  const seedvr2Model = model("seedvr2Model", "SeedVR2 model");
  const seedvr2Resolution = number(
    "seedvr2Resolution",
    "SeedVR2 target",
    1,
    undefined,
    true,
  );
  const seedvr2MaxResolution = number(
    "seedvr2MaxResolution",
    "SeedVR2 maximum",
    1,
    undefined,
    true,
  );
  const seedvr2Correction = requiredText(
    "seedvr2ColorCorrection",
    "SeedVR2 color correction",
  );
  const seedvr2Seed = seed(
    "seedvr2Seed",
    "SeedVR2 seed",
    4_294_967_295n,
  );
  const blendModel = model("blendUpscaleModel", "Blend upscaler");
  const blendRefiner = model(
    "blendRefinerModel",
    "Blend refiner",
    true,
  );
  const blendFactor = number("blendFactor", "Blend strength", 0, 1);
  const blendMode = requiredText("blendMode", "Blend mode");
  const directModel = model("modelUpscaleModel", "Direct upscaler");
  const directResolution = number(
    "modelUpscaleResolution", "Model upscale target", 64, 4096, true,
  );
  const dlss5Intensity = number("dlss5Intensity", "DLSS 5 intensity", 0, 2);
  if (!["before-upscale", "final"].includes(values.dlss5Position)) {
    errors.dlss5Position = "Choose before upscaling or the final step for DLSS 5.";
  }
  const dlss5Style = number("dlss5Style", "DLSS 5 style", 0, 2, true);
  const dlss5Tone = number("dlss5Tone", "DLSS 5 tone", 0, 2);
  const dlss5Structure = number("dlss5Structure", "DLSS 5 structure", 0, 2);
  const dlss5Skin = number("dlss5Skin", "DLSS 5 skin response", -1, 2);
  const dlss5Seed = values.dlss5Seed.trim().toLowerCase() === "generation"
    ? "generation"
    : seed("dlss5Seed", "DLSS 5 seed", 4_294_967_295n);
  if (
    values.modelUpscaleEnabled &&
    (values.tiledRedrawEnabled || values.seedvr2Enabled || values.blendEnabled)
  ) {
    errors.modelUpscaleEnabled =
      "Model upscale cannot be combined with tiled redraw, SeedVR2, or blend.";
  }
  const dlssSize = values.dlss5Position === "before-upscale"
    ? { width: Number(values.width), height: Number(values.height) }
    : expectedOutputSize(values);
  if (
    values.dlss5Enabled && Number(values.dlss5Intensity) > 0 &&
    dlssSize && Math.min(dlssSize.width, dlssSize.height) < 33
  ) {
    errors.dlss5Enabled = "DLSS 5 needs at least 33 pixels on each input side.";
  }
  if (values.colorMatchEnabled && !values.tiledRedrawEnabled) {
    errors.colorMatchEnabled = "ColorMatch requires tiled redraw.";
  }
  if (values.blendEnabled && !values.seedvr2Enabled) {
    errors.blendEnabled = "Blend requires SeedVR2.";
  }

  const revision = values.enhancementPreset !== "custom"
    ? number(
        "enhancementRevision",
        "Pipeline preset revision",
        1,
        undefined,
        true,
      )
    : null;
  if (
    Object.keys(errors).length > 0 ||
    tiledModel === null ||
    tiledUpscale === null ||
    tiledSteps === null ||
    tiledSampler === null ||
    tiledScheduler === null ||
    tiledDenoise === null ||
    tiledTraversal === null ||
    tiledSeed === null ||
    colorMethod === null ||
    colorStrength === null ||
    seedvr2Model === null ||
    seedvr2Resolution === null ||
    seedvr2MaxResolution === null ||
    seedvr2Correction === null ||
    seedvr2Seed === null ||
    blendModel === null ||
    blendFactor === null ||
    blendMode === null ||
    directModel === null ||
    directResolution === null ||
    dlss5Intensity === null ||
    dlss5Style === null ||
    dlss5Tone === null ||
    dlss5Structure === null ||
    dlss5Skin === null ||
    dlss5Seed === null
  ) {
    return null;
  }
  return {
    preset: values.enhancementPreset || "custom",
    ...(revision === null ? {} : { revision }),
    model_upscale: {
      enabled: values.modelUpscaleEnabled,
      model: directModel,
      resolution: directResolution,
    },
    dlss5: {
      enabled: values.dlss5Enabled,
      position: values.dlss5Position,
      intensity: dlss5Intensity,
      style: dlss5Style,
      tone: dlss5Tone,
      structure: dlss5Structure,
      skin: dlss5Skin,
      auto_mask: values.dlss5AutoMask,
      seed: dlss5Seed === "generation" ? "generation" : Number(dlss5Seed),
    },
    tiled_redraw: {
      enabled: values.tiledRedrawEnabled,
      model: values.tiledRedrawModel.trim() || null,
      ...(values.tiledRedrawLoras.length > 0
        ? {
            loras: values.tiledRedrawLoras.map((entry) => ({
              name: entry.name,
              strength: entry.strength,
              triggers: [...(entry.triggers ?? [])],
              ...(entry.trigger_disabled ? { trigger_disabled: true } : {}),
            })),
          }
        : {}),
      upscale_model: tiledModel,
      upscale_by: tiledUpscale,
      steps: tiledSteps,
      sampler: tiledSampler,
      scheduler: tiledScheduler,
      denoise: tiledDenoise,
      traversal: tiledTraversal,
      seed: tiledSeed,
    },
    color_match: {
      enabled: values.colorMatchEnabled,
      method: colorMethod,
      strength: colorStrength,
    },
    seedvr2: {
      enabled: values.seedvr2Enabled,
      model: seedvr2Model,
      resolution: seedvr2Resolution,
      max_resolution: seedvr2MaxResolution,
      color_correction: seedvr2Correction,
      seed: Number(seedvr2Seed),
      degrid: values.seedvr2Degrid,
    },
    blend: {
      enabled: values.blendEnabled,
      upscale_model: blendModel,
      refiner_model: blendRefiner,
      factor: blendFactor,
      mode: blendMode,
    },
  };
}

const ZH_GENERATION_ERRORS: Record<string, string> = {
  "MOSS DMD requires 8 steps and CFG 1, without negative prompts.":
    "MOSS DMD 要求 8 步、CFG 1，且不使用负面提示词。",
  "MOSS-Image-SFT uses its bundled FLUX.2 VAE.":
    "MOSS-Image-SFT 使用自带的 FLUX.2 VAE。",
  "MOSS-Image-SFT does not support Krea-only features.":
    "MOSS-Image-SFT 不支持 Krea 专用功能。",
  "MOSS-Image-SFT dimensions must be multiples of 16.":
    "MOSS-Image-SFT 的图像尺寸必须是 16 的倍数。",
  "Model upscale cannot be combined with tiled redraw, SeedVR2, or blend.":
    "模型直接放大不能与分块重绘、SeedVR2 或混合同时启用。",
  "DLSS 5 needs at least 33 pixels on each input side.":
    "DLSS 5 要求输入图像的每一边至少为 33 像素。",
  "Choose before upscaling or the final step for DLSS 5.":
    "请选择在放大前或最后一步运行 DLSS 5。",
  "Fast performance and Explore variation cannot be combined.":
    "快速性能与探索变化不能同时启用。",
  "Explore variation uses the base model without LoRAs.":
    "探索变化仅使用基础模型，不支持 LoRA。",
  "Fast and Explore are available only for direct text generation.":
    "快速与探索模式仅支持直接文本生成。",
  "Fast and Explore do not support tiled redraw.":
    "快速与探索模式不支持分块重绘。",
  "Fast and Explore do not support negative guidance.":
    "快速与探索模式不支持负向引导。",
  "Output subdirectory must be at most 1,024 characters.":
    "输出子目录最多可包含 1,024 个字符。",
  "Use a relative path with forward slashes.": "请使用以正斜杠分隔的相对路径。",
  "Output subdirectory cannot contain “..”.":
    "输出子目录不能包含“..”。",
  "Output subdirectory cannot contain hidden path components.":
    "输出子目录不能包含隐藏路径组件。",
  "The comparisons directory is reserved for evaluations.":
    "comparisons 目录由评测系统专用。",
  [`Use at most ${MAX_LORAS} LoRAs.`]: `最多可使用 ${MAX_LORAS} 个 LoRA。`,
  "Use a safe LoRA library identifier.": "请输入安全的 LoRA 库标识符。",
  [`LoRA strength must be between -${MAX_LORA_STRENGTH} and ${MAX_LORA_STRENGTH}.`]:
    `LoRA 强度必须介于 -${MAX_LORA_STRENGTH} 和 ${MAX_LORA_STRENGTH} 之间。`,
  "Use a valid LoRA prompt trigger.": "请输入有效的 LoRA 提示词触发短语。",
  "ColorMatch requires tiled redraw.": "ColorMatch 需要启用分块重绘。",
  "Blend requires SeedVR2.": "混合需要启用 SeedVR2。",
  "Visual Relay requires CFG 1.": "Visual Relay 要求 CFG 为 1。",
  "Visual Relay does not support negative guidance.":
    "Visual Relay 不支持负向引导。",
  "Visual Relay does not support anatomy review.":
    "Visual Relay 不支持人体结构审查。",
  "Visual Relay does not support tiled redraw.":
    "Visual Relay 不支持分块重绘。",
  "Visual Relay cannot be combined with uploaded Identity Edit references.":
    "Visual Relay 不能与已上传的身份编辑参考图同时使用。",
  "Visual Relay target must not exceed 4,300,000 pixels; use SeedVR2 for larger output.":
    "Visual Relay 目标不能超过 4,300,000 像素；如需更大输出，请使用 SeedVR2。",
  "Structure control is unavailable on this worker.":
    "此工作节点暂不支持结构参考图。",
  "Upload the structure reference again.":
    "请重新上传结构参考图。",
  "Structure control type must be depth.":
    "结构控制类型必须为 depth。",
  "Structure control mode must be Fast or High fidelity.":
    "结构控制模式必须为快速或高保真。",
  "Structure control requires CFG 1.":
    "结构控制要求 CFG 为 1。",
  "Structure control does not support negative guidance.":
    "结构控制不支持负向引导。",
  "Structure control does not support anatomy review.":
    "结构控制不支持人体结构审查。",
  "Structure control does not support tiled redraw.":
    "结构控制不支持分块重绘。",
  "Structure control cannot be combined with Visual Relay.":
    "结构控制不能与 Visual Relay 同时使用。",
  "Structure control cannot be combined with Identity Edit.":
    "结构控制不能与身份编辑同时使用。",
  "Structure-controlled target must not exceed 4,300,000 pixels; use SeedVR2 for larger output.":
    "结构控制目标不能超过 4,300,000 像素；如需更大输出，请使用 SeedVR2。",
  "Style Reference is unavailable on this worker.":
    "此工作节点暂不支持风格参考。",
  "Add one or two Style Reference images.":
    "请添加一张或两张风格参考图。",
  "Upload the Style Reference images again.":
    "请重新上传风格参考图。",
  "A Style Reference image is no longer available; replace or remove it.":
    "一张风格参考图已不可用；请替换或移除。",
  "Style Reference images must be different.":
    "两张风格参考图不能相同。",
  "Style Reference cannot be combined with another image-guidance mode.":
    "风格参考不能与其他图像引导模式同时使用。",
  "Style Reference uses Standard performance and Stable variation.":
    "风格参考使用标准性能与稳定变化。",
  "Style Reference requires exactly 8 base-render steps.":
    "风格参考要求基础渲染严格使用 8 步。",
  "Style Reference requires CFG 1.":
    "风格参考要求 CFG 为 1。",
  "Style Reference supports one character and only LoRAs explicitly marked compatible in the worker catalog.":
    "风格参考支持一个角色，并且仅可同时使用工作节点清单中明确标记为兼容的 LoRA。",
  "Style Reference does not support negative guidance.":
    "风格参考不支持负向引导。",
  "Style Reference does not support anatomy review.":
    "风格参考不支持人体结构审查。",
  "Style Reference does not support tiled redraw.":
    "风格参考不支持分块重绘。",
  "Enter a prompt to generate an image.": "请输入用于生成图像的提示词。",
  [`Prompt must be at most ${MAX_PROMPT_LENGTH.toLocaleString()} characters.`]:
    `提示词最多可包含 ${MAX_PROMPT_LENGTH.toLocaleString()} 个字符。`,
  "Choose a framing.": "请选择画幅。",
  "Dimensions must be greater than zero.": "图像尺寸必须大于零。",
  "Dimensions must be multiples of 8.": "图像尺寸必须是 8 的倍数。",
  [`Dimensions cannot exceed ${MAX_DIMENSION.toLocaleString()} px.`]:
    `图像尺寸不能超过 ${MAX_DIMENSION.toLocaleString()} 像素。`,
  "Base image cannot exceed 16,777,216 pixels.":
    "基础图像不能超过 16,777,216 像素。",
  "Set the number of steps.": "请设置步数。",
  [`Steps must be between ${MIN_COMPOSER_STEPS} and ${MAX_COMPOSER_STEPS}.`]:
    `步数必须介于 ${MIN_COMPOSER_STEPS} 和 ${MAX_COMPOSER_STEPS} 之间。`,
  "Choose a random or fixed seed.": "请选择随机或固定种子。",
  "Seed must be “random” or an unsigned 64-bit integer.":
    "种子必须为“random”或无符号 64 位整数。",
  "Seed must not exceed 18,446,744,073,709,551,615.":
    "种子不能超过 18,446,744,073,709,551,615。",
  "Select a model.": "请选择模型。",
  "Use a checkpoint ID or filename, not a path.":
    "请使用检查点 ID 或文件名，而不是路径。",
  "Negative prompt must be at most 32,768 characters.":
    "负向提示词最多可包含 32,768 个字符。",
  "Set CFG.": "请设置 CFG。",
  "CFG must be greater than zero.": "CFG 必须大于零。",
  "Select a sampler.": "请选择采样器。",
  "Select a scheduler.": "请选择调度器。",
  "Set negative guidance strength.": "请设置负向引导强度。",
  "Negative guidance strength must be between 0 and 1.":
    "负向引导强度必须介于 0 和 1 之间。",
  "Set negative guidance steps.": "请设置负向引导步数。",
  "Negative guidance steps must be between 1 and 100.":
    "负向引导步数必须介于 1 和 100 之间。",
  "CFG must be 1 when negative guidance is enabled.":
    "启用负向引导时，CFG 必须为 1。",
  "Add a negative prompt when negative guidance is enabled.":
    "启用负向引导时，请添加负向提示词。",
  "Visual Relay mode must be off, fast, or fidelity.":
    "Visual Relay 模式必须为 off、fast 或 fidelity。",
  [`Visual Relay source instructions must be at most ${MAX_VISUAL_RELAY_PREFIX_LENGTH.toLocaleString()} characters.`]:
    `视觉中继源媒介指令最多可包含 ${MAX_VISUAL_RELAY_PREFIX_LENGTH.toLocaleString()} 个字符。`,
  [`Visual Relay target instructions must be at most ${MAX_VISUAL_RELAY_PREFIX_LENGTH.toLocaleString()} characters.`]:
    `视觉中继目标媒介指令最多可包含 ${MAX_VISUAL_RELAY_PREFIX_LENGTH.toLocaleString()} 个字符。`,
  "Choose PNG, JPEG, or WebP.": "请选择 PNG、JPEG 或 WebP。",
  "Choose a framing before saving reusable settings.":
    "保存可复用设置前，请选择画幅。",
  "Select a model before saving reusable settings.":
    "保存可复用设置前，请选择模型。",
  "Select a sampler before saving reusable settings.":
    "保存可复用设置前，请选择采样器。",
  "Select a scheduler before saving reusable settings.":
    "保存可复用设置前，请选择调度器。",
  "Set CFG before saving reusable settings.":
    "保存可复用设置前，请设置 CFG。",
  "Set guidance strength before saving reusable settings.":
    "保存可复用设置前，请设置引导强度。",
  "Set guidance steps before saving reusable settings.":
    "保存可复用设置前，请设置引导步数。",
};

const ZH_GENERATION_LABELS: Record<string, string> = {
  Width: "宽度",
  Height: "高度",
  Steps: "步数",
  "Tiled redraw upscaler": "分块重绘放大模型",
  "Tiled redraw scale": "分块重绘倍率",
  "Tiled redraw steps": "分块重绘步数",
  "Tiled redraw sampler": "分块重绘采样器",
  "Tiled redraw scheduler": "分块重绘调度器",
  "Tiled redraw denoise": "分块重绘降噪强度",
  "Tiled redraw traversal": "分块重绘遍历方式",
  "Tiled redraw seed": "分块重绘种子",
  "ColorMatch method": "ColorMatch 方法",
  "ColorMatch strength": "ColorMatch 强度",
  "SeedVR2 model": "SeedVR2 模型",
  "SeedVR2 target": "SeedVR2 目标尺寸",
  "SeedVR2 maximum": "SeedVR2 最大尺寸",
  "SeedVR2 color correction": "SeedVR2 色彩校正",
  "SeedVR2 seed": "SeedVR2 种子",
  "Blend upscaler": "混合放大模型",
  "Blend refiner": "混合精修模型",
  "Blend strength": "混合强度",
  "Blend mode": "混合模式",
  "Pipeline preset revision": "流程预设版本",
  CFG: "CFG",
  "Negative guidance strength": "负向引导强度",
  "Negative guidance steps": "负向引导步数",
  "Visual Relay mode": "Visual Relay 模式",
  "Visual Relay source instructions": "视觉中继源媒介指令",
  "Visual Relay target instructions": "视觉中继目标媒介指令",
  "Structure strength": "结构强度",
};

function localizeGenerationError(message: string, locale: Locale): string {
  if (locale !== "zh-CN") return message;
  const exact = ZH_GENERATION_ERRORS[message];
  if (exact) return exact;
  const duplicate = /^(.*) is listed twice\.$/.exec(message);
  if (duplicate) return `${duplicate[1]} 被重复添加。`;
  const patterns: Array<[RegExp, (label: string, value?: string, max?: string) => string]> = [
    [/^(.+) must be a whole number\.$/, (label) => `${label}必须是整数。`],
    [/^(.+) is too large\.$/, (label) => `${label}过大。`],
    [/^(.+) must be a finite number\.$/, (label) => `${label}必须是有限数值。`],
    [/^(.+) is required\.$/, (label) => `${label}为必填项。`],
    [/^(.+) must be a model ID, not a path\.$/, (label) =>
      `${label}必须是模型 ID，不能是路径。`],
    [/^(.+) must be at least (.+)\.$/, (label, value) =>
      `${label}必须至少为 ${value}。`],
    [/^(.+) must be between (.+) and (.+)\.$/, (label, value, max) =>
      `${label}必须介于 ${value} 和 ${max} 之间。`],
    [/^(.+) must be an unsigned integer\.$/, (label) =>
      `${label}必须是无符号整数。`],
  ];
  for (const [pattern, format] of patterns) {
    const match = pattern.exec(message);
    if (match) {
      return format(
        ZH_GENERATION_LABELS[match[1]] ?? match[1],
        match[2],
        match[3],
      );
    }
  }
  return message;
}

export function localizeGenerationErrors(
  errors: GenerationErrors,
  locale: Locale,
): GenerationErrors {
  if (locale !== "zh-CN") return errors;
  return Object.fromEntries(
    Object.entries(errors).map(([field, message]) => [
      field,
      localizeGenerationError(message, locale),
    ]),
  ) as GenerationErrors;
}

export function validateGenerationForm(
  values: GenerationFormValues,
  locale: Locale = "en-US",
  context: GenerationValidationContext = {},
): GenerationValidation {
  const moss = context.backend
    ? context.backend.family === "moss_image"
    : isMossModel(values.model) || values.mossWorkflow === "two-pass" || values.mossWorkflow === "fast";
  const dmd = context.backend
    ? context.backend.family === "moss_image" && context.backend.variant === "dmd"
    : isMossDmdModel(values.model);
  const errors: GenerationErrors = {};
  const prompt = values.prompt.trim();
  const params: NonNullable<JobSubmission["params"]> = {};
  let control: JobSubmission["control"];

  if (!prompt && values.editMode !== "remove_background") {
    errors.prompt = "Enter a prompt to generate an image.";
  } else if (prompt.length > MAX_PROMPT_LENGTH) {
    errors.prompt = `Prompt must be at most ${MAX_PROMPT_LENGTH.toLocaleString()} characters.`;
  }

  params.performance_mode = values.performanceMode;
  params.acceleration_mode = values.accelerationMode;
  params.variation_mode = values.variationMode;
  const twoPass = values.mossWorkflow === "two-pass";
  const fastMoss = values.mossWorkflow === "fast";
  const policy = context.backend?.composer;
  const workflowOption = policy?.workflows.find((item) => item.id === (values.workflow ?? values.mossWorkflow));
  if (policy?.workflow_param === "workflow" && values.workflow) params.workflow = values.workflow;
  else if (moss && !dmd) params.moss_workflow = values.mossWorkflow;
  if ((twoPass || fastMoss) && (!moss || dmd)) errors.mossWorkflow = "MOSS two-pass requires a MOSS SFT model.";
  if (policy?.workflow_param === "workflow" && values.workflow && !workflowOption) errors.mossWorkflow = "Choose a supported workflow.";
  if (
    values.performanceMode === "fast" &&
    values.variationMode === "explore"
  ) {
    errors.performanceMode =
      "Fast performance and Explore variation cannot be combined.";
  }

  const widthRaw = values.width.trim();
  const heightRaw = values.height.trim();
  if (!widthRaw || !heightRaw) {
    errors.dimensions = "Choose a framing.";
  } else {
    const width = parseInteger(
      widthRaw,
      "width",
      "Width",
      errors,
    );
    const height = parseInteger(
      heightRaw,
      "height",
      "Height",
      errors,
    );
    if (width !== null && height !== null) {
      if (width < 1 || height < 1) {
        errors.dimensions = "Dimensions must be greater than zero.";
      } else if (width % 8 !== 0 || height % 8 !== 0) {
        errors.dimensions = "Dimensions must be multiples of 8.";
      } else if (width > MAX_DIMENSION || height > MAX_DIMENSION) {
        errors.dimensions = `Dimensions cannot exceed ${MAX_DIMENSION.toLocaleString()} px.`;
      } else if (width * height > MAX_PIXELS) {
        errors.dimensions = "Base image cannot exceed 16,777,216 pixels.";
      } else {
        params.width = width;
        params.height = height;
      }
    }
  }

  const stepsRaw = values.steps.trim();
  if (!stepsRaw) {
    errors.steps = "Set the number of steps.";
  } else {
    const steps = parseInteger(
      stepsRaw,
      "steps",
      "Steps",
      errors,
    );
    if (steps !== null) {
      const fixedWorkflowSteps = workflowOption?.fixed_steps ? workflowOption.steps : undefined;
      const minimumSteps = fixedWorkflowSteps ?? (policy ? policy.fixed_steps ?? (values.performanceMode === "fast" ? 4 : policy.steps_min) :
        twoPass ? 25 : context.backend?.fixed_steps ?? (dmd ? 8 : moss ? 1 : values.performanceMode === "fast" ? 4 : MIN_COMPOSER_STEPS));
      const maximumSteps = fixedWorkflowSteps ?? (policy ? policy.fixed_steps ?? policy.steps_max :
        twoPass ? 25 : context.backend?.fixed_steps ?? (dmd ? 8 : moss ? MAX_STEPS : MAX_COMPOSER_STEPS));
      if (steps < minimumSteps || steps > maximumSteps) {
        errors.steps =
          `Steps must be between ${minimumSteps} and ` +
          `${maximumSteps}.`;
      } else {
        params.steps = steps;
      }
    }
  }

  const seedRaw = values.seed.trim();
  if (!seedRaw) {
    errors.seed = "Choose a random or fixed seed.";
  } else {
    if (seedRaw.toLowerCase() === "random") {
      params.seed = "random";
    } else if (!/^\d+$/.test(seedRaw)) {
      errors.seed = "Seed must be “random” or an unsigned 64-bit integer.";
    } else {
      try {
        const seed = BigInt(seedRaw);
        if (seed > MAX_UINT64) {
          errors.seed =
            "Seed must not exceed 18,446,744,073,709,551,615.";
        } else {
          params.seed = seed;
        }
      } catch {
        errors.seed = "Seed must be “random” or an unsigned 64-bit integer.";
      }
    }
  }

  const model = values.model.trim();
  if (!model) {
    errors.model = "Select a model.";
  } else {
    const modelParts = model.split("/");
    if (
      model.length > 255 ||
      model === "." ||
      model === ".." ||
      model.includes("\\") ||
      modelParts.length > 2 ||
      modelParts.some((part) => !part || part === "." || part === "..")
    ) {
      errors.model = "Use a checkpoint ID or filename, not a path.";
    } else {
      params.model = model;
    }
  }
  const decodeVae = values.decodeVae?.trim() ?? "";
  if (decodeVae) {
    if (context.backend && !context.backend.backend_params.includes("decode_vae")) {
      errors.decodeVae = `${context.backend.display_name} does not support a separate decode VAE.`;
    } else if (moss && !decodeVae.toLowerCase().includes("flux2")) {
      errors.decodeVae = "MOSS-Image-SFT uses a FLUX.2 VAE.";
    } else if (
      decodeVae.length > 255 ||
      decodeVae === "." ||
      decodeVae === ".." ||
      decodeVae.includes("/") ||
      decodeVae.includes("\\")
    ) {
      errors.decodeVae = "Use a checkpoint ID or filename, not a path.";
    } else if (
      context.backend?.decode_vaes &&
      context.backend.decode_vaes.length > 0 &&
      !context.backend.decode_vaes.includes(decodeVae)
    ) {
      errors.decodeVae = `${context.backend.display_name} does not support this decode VAE.`;
    } else {
      params.decode_vae = decodeVae;
    }
  }
  const vaeDegridSupported = context.backend
    ? context.backend.backend_params.includes("vae_degrid")
    : !moss;
  if (vaeDegridSupported) {
    params.vae_degrid = values.vaeDegrid;
  }
  if (dmd) {
    const protocol = "MOSS DMD requires 8 steps and CFG 1, without negative prompts.";
    if (Number(values.steps) !== 8) errors.steps = protocol;
    if (Number(values.cfg) !== 1) errors.cfg = protocol;
    if (values.negativePrompt.trim()) errors.negativePrompt = protocol;
  }

  const negativePrompt = values.negativePrompt.trim();
  if (negativePrompt.length > MAX_PROMPT_LENGTH) {
    errors.negativePrompt =
      "Negative prompt must be at most 32,768 characters.";
  } else {
    params.negative_prompt = negativePrompt;
  }

  const cfgRaw = values.cfg.trim();
  let cfg: number | null = null;
  if (!cfgRaw) {
    errors.cfg = "Set CFG.";
  } else {
    cfg = parseFiniteNumber(cfgRaw, "cfg", "CFG", errors);
    if (cfg !== null) {
      if (cfg <= 0) {
        errors.cfg = "CFG must be greater than zero.";
      } else {
        params.cfg = cfg;
      }
    }
  }

  params.anatomy_review = values.anatomyReview;
  params.final_cleanup = values.finalCleanup;
  params.restoration_mode = values.restorationMode;
  params.tonal_balance = values.tonalBalance;
  const promptStyle = values.promptStyle || "off";
  params.prompt_style = promptStyle;
  if (promptStyle === "custom") {
    const prefix = values.promptPrefix.trim();
    if (prefix.length > 2_048) {
      errors.promptPrefix = "Custom prefix must be at most 2,048 characters.";
    } else {
      params.prompt_prefix = prefix;
    }
  }
  const visualRelayMode = compatibleVisualRelayMode(
    values.visualRelayMode,
  );
  if (visualRelayMode === null) {
    errors.visualRelayMode =
      "Visual Relay mode must be off, fast, or fidelity.";
  } else {
    params.visual_relay_mode = visualRelayMode;
    if (visualRelayMode !== "off") {
      const sourcePrefix = values.visualRelaySourcePrefix.trim();
      const targetPrefix = values.visualRelayTargetPrefix.trim();
      if (sourcePrefix.length > MAX_VISUAL_RELAY_PREFIX_LENGTH) {
        errors.visualRelaySourcePrefix =
          `Visual Relay source instructions must be at most ` +
          `${MAX_VISUAL_RELAY_PREFIX_LENGTH.toLocaleString()} characters.`;
      } else {
        params.visual_relay_source_prefix = sourcePrefix;
      }
      if (targetPrefix.length > MAX_VISUAL_RELAY_PREFIX_LENGTH) {
        errors.visualRelayTargetPrefix =
          `Visual Relay target instructions must be at most ` +
          `${MAX_VISUAL_RELAY_PREFIX_LENGTH.toLocaleString()} characters.`;
      } else {
        params.visual_relay_target_prefix = targetPrefix;
      }
    }
  }
  const finalCleanupStrength = parseFiniteNumber(
    values.finalCleanupStrength.trim(),
    "finalCleanupStrength",
    "Final cleanup strength",
    errors,
  );
  if (finalCleanupStrength !== null) {
    if (finalCleanupStrength < 0 || finalCleanupStrength > 1) {
      errors.finalCleanupStrength =
        "Final cleanup strength must be between 0 and 1.";
    } else {
      params.final_cleanup_strength = finalCleanupStrength;
    }
  }
  const restorationStrength = parseFiniteNumber(
    values.restorationStrength.trim(),
    "restorationStrength",
    "Restoration strength",
    errors,
  );
  if (!RESTORATION_MODES.includes(values.restorationMode)) {
    errors.restorationMode = "Choose a supported restoration mode.";
  }
  if (restorationStrength !== null) {
    if (restorationStrength < 0 || restorationStrength > 1) {
      errors.restorationStrength =
        "Restoration strength must be between 0 and 1.";
    } else {
      params.restoration_strength = restorationStrength;
    }
  }
  if (!values.sampler) errors.sampler = "Select a sampler.";
  else params.sampler = values.sampler;
  if (!values.scheduler) errors.scheduler = "Select a scheduler.";
  else params.scheduler = values.scheduler;

  const guidanceStrengthRaw = values.negativeGuidanceStrength.trim();
  let guidanceStrength: number | null = null;
  if (!guidanceStrengthRaw) {
    errors.negativeGuidanceStrength = "Set negative guidance strength.";
  } else {
    guidanceStrength = parseFiniteNumber(
      guidanceStrengthRaw,
      "negativeGuidanceStrength",
      "Negative guidance strength",
      errors,
    );
    if (guidanceStrength !== null) {
      if (guidanceStrength < 0 || guidanceStrength > 1) {
        errors.negativeGuidanceStrength =
          "Negative guidance strength must be between 0 and 1.";
      } else {
        params.negative_guidance_strength = guidanceStrength;
      }
    }
  }

  const guidanceStepsRaw = values.negativeGuidanceSteps.trim();
  if (!guidanceStepsRaw) {
    errors.negativeGuidanceSteps = "Set negative guidance steps.";
  } else {
    const guidanceSteps = parseInteger(
      guidanceStepsRaw,
      "negativeGuidanceSteps",
      "Negative guidance steps",
      errors,
    );
    if (guidanceSteps !== null) {
      if (guidanceSteps < 1 || guidanceSteps > MAX_STEPS) {
        errors.negativeGuidanceSteps =
          "Negative guidance steps must be between 1 and 100.";
      } else {
        params.negative_guidance_steps = guidanceSteps;
      }
    }
  }

  if (guidanceStrength !== null && guidanceStrength > 0) {
    if (cfg !== null && cfg !== 1) {
      errors.cfg = "CFG must be 1 when negative guidance is enabled.";
    }
    if (!negativePrompt) {
      errors.negativePrompt =
        "Add a negative prompt when negative guidance is enabled.";
    }
    if (
      values.performanceMode === "fast" ||
      values.variationMode === "explore"
    ) {
      errors.negativeGuidanceStrength =
        "Fast and Explore do not support negative guidance.";
    }
  }

  if (values.visualRelayMode !== "off") {
    if (
      params.width !== undefined &&
      params.height !== undefined &&
      params.width * params.height > MAX_VISUAL_RELAY_PIXELS
    ) {
      errors.dimensions =
        "Visual Relay target must not exceed 4,300,000 pixels; use SeedVR2 for larger output.";
    }
    if (cfg !== null && cfg !== 1) {
      errors.cfg = "Visual Relay requires CFG 1.";
    }
    if (guidanceStrength !== null && guidanceStrength > 0) {
      errors.negativeGuidanceStrength =
        "Visual Relay does not support negative guidance.";
    }
    if (values.anatomyReview) {
      errors.anatomyReview =
        "Visual Relay does not support anatomy review.";
    }
    if (values.tiledRedrawEnabled) {
      errors.tiledRedrawEnabled =
        "Visual Relay does not support tiled redraw.";
    }
    if (context.identityEnabled) {
      errors.identity =
        "Visual Relay cannot be combined with uploaded Identity Edit references.";
    }
  }

  const structureReference = context.structureControlReference;
  if (structureReference) {
    if (!context.structureControlAvailable) {
      errors.structureControl =
        "Structure control is unavailable on this worker.";
    }
    if (!/^[0-9a-f]{32}$/.test(structureReference.id)) {
      errors.structureControl = "Upload the structure reference again.";
    }
    if (values.structureControlType !== "depth") {
      errors.structureControl =
        "Structure control type must be depth.";
    }
    if (
      values.structureControlMode !== "fast" &&
      values.structureControlMode !== "fidelity"
    ) {
      errors.structureControl =
        "Structure control mode must be Fast or High fidelity.";
    }
    const structureStrength = parseFiniteNumber(
      values.structureControlStrength.trim(),
      "structureControlStrength",
      "Structure strength",
      errors,
    );
    if (structureStrength !== null) {
      if (
        structureStrength < MIN_STRUCTURE_CONTROL_STRENGTH ||
        structureStrength > MAX_STRUCTURE_CONTROL_STRENGTH
      ) {
        errors.structureControlStrength =
          `Structure strength must be between ` +
          `${MIN_STRUCTURE_CONTROL_STRENGTH} and ` +
          `${MAX_STRUCTURE_CONTROL_STRENGTH}.`;
      } else if (values.structureControlType === "depth") {
        control = {
          image: structureReference.id,
          type: values.structureControlType,
          mode: values.structureControlMode,
          strength: structureStrength,
        };
      }
    }
    if (values.visualRelayMode !== "off") {
      errors.structureControl =
        "Structure control cannot be combined with Visual Relay.";
    }
    if (context.identityEnabled) {
      errors.structureControl =
        "Structure control cannot be combined with Identity Edit.";
    }
    if (cfg !== null && cfg !== 1) {
      errors.cfg = "Structure control requires CFG 1.";
    }
    if (guidanceStrength !== null && guidanceStrength > 0) {
      errors.negativeGuidanceStrength =
        "Structure control does not support negative guidance.";
    }
    if (values.anatomyReview) {
      errors.anatomyReview =
        "Structure control does not support anatomy review.";
    }
    if (values.tiledRedrawEnabled) {
      errors.tiledRedrawEnabled =
        "Structure control does not support tiled redraw.";
    }
    if (
      params.width !== undefined &&
      params.height !== undefined &&
      params.width * params.height > MAX_VISUAL_RELAY_PIXELS
    ) {
      errors.dimensions =
        "Structure-controlled target must not exceed 4,300,000 pixels; " +
        "use SeedVR2 for larger output.";
    }
  }

  const loras = validateLoras(values.loras, errors);
  if (loras !== null) {
    params.loras = loras;
  }
  const styleReferenceEnabled = context.styleReferenceEnabled === true;
  const styleReferences = context.styleReferences ?? [];
  if (styleReferenceEnabled) {
    if (!context.styleReferenceAvailable) {
      errors.styleReference =
        "Style Reference is unavailable on this worker.";
    } else if (
      styleReferences.length < 1 ||
      styleReferences.length > 2
    ) {
      errors.styleReference = "Add one or two Style Reference images.";
    } else if (
      styleReferences.some(
        (reference) => !/^[0-9a-f]{32}$/.test(reference.id),
      )
    ) {
      errors.styleReference = "Upload the Style Reference images again.";
    } else if (
      styleReferences.some((reference) =>
        context.unavailableStyleReferenceIds?.has(reference.id)
      )
    ) {
      errors.styleReference =
        "A Style Reference image is no longer available; replace or remove it.";
    } else if (
      new Set(styleReferences.map((reference) => reference.id)).size !==
      styleReferences.length
    ) {
      errors.styleReference =
        "Style Reference images must be different.";
    }
    if (
      context.identityEnabled ||
      control !== undefined ||
      visualRelayMode !== "off"
    ) {
      errors.styleReference =
        "Style Reference cannot be combined with another image-guidance mode.";
    }
    if (
      values.performanceMode !== "standard" ||
      values.variationMode !== "stable"
    ) {
      errors.performanceMode =
        "Style Reference uses Standard performance and Stable variation.";
    }
    if (values.steps !== "8") {
      errors.steps = "Style Reference requires exactly 8 base-render steps.";
    }
    if (cfg !== 1) {
      errors.cfg = "Style Reference requires CFG 1.";
    }
    if (
      loras !== null &&
      (
        loras.filter(({ name }) => context.characterPaths?.has(name))
          .length > 1 ||
        loras.some(
          ({ name }) =>
            !context.styleReferenceCompatiblePaths?.has(name),
        )
      )
    ) {
      errors.loras =
        "Style Reference supports one character and only LoRAs explicitly " +
        "marked compatible in the worker catalog.";
    }
    if (guidanceStrength !== null && guidanceStrength > 0) {
      errors.negativeGuidanceStrength =
        "Style Reference does not support negative guidance.";
    }
    if (values.anatomyReview) {
      errors.anatomyReview =
        "Style Reference does not support anatomy review.";
    }
    if (values.tiledRedrawEnabled) {
      errors.tiledRedrawEnabled =
        "Style Reference does not support tiled redraw.";
    }
  }
  if (
    values.variationMode === "explore" &&
    loras !== null &&
    loras.length > 0
  ) {
    errors.loras = "Explore variation uses the base model without LoRAs.";
  }
  if (
    (values.performanceMode === "fast" ||
      values.variationMode === "explore") &&
    visualRelayMode !== null &&
    visualRelayMode !== "off"
  ) {
    errors.visualRelayMode =
      "Fast and Explore are available only for direct text generation.";
  }
  if (
    (values.performanceMode === "fast" ||
      values.variationMode === "explore") &&
    control !== undefined
  ) {
    errors.structureControl =
      "Fast and Explore are available only for direct text generation.";
  }
  if (
    (values.performanceMode === "fast" ||
      values.variationMode === "explore") &&
    values.tiledRedrawEnabled
  ) {
    errors.tiledRedrawEnabled =
      "Fast and Explore do not support tiled redraw.";
  }

  const subdir = validateOutputSubdir(values.outputSubdir, errors);
  if (!OUTPUT_FORMATS.includes(values.outputFormat)) {
    errors.outputFormat = "Choose PNG, JPEG, or WebP.";
  }
  const enhancement = validateEnhancement(values, errors);
  if (moss) {
    const unsupported = "MOSS-Image-SFT does not support Krea-only features.";
    const mossSupportsLoras = context.backend
      ? context.backend.lora_formats.length > 0
      : !isMossDmdModel(values.model);
    const mossSupportsRedraw = context.backend
      ? context.backend.capabilities.includes("finish.tiled-redraw")
      : !dmd;
    const expectedSampler = twoPass ? "er_sde" : context.backend?.default_sampler ?? (dmd ? "euler" : "er_sde");
    const expectedScheduler = twoPass ? "simple" : context.backend?.default_scheduler ?? (dmd ? "moss" : "beta");
    const allowedSamplers = !twoPass && context.backend?.samplers.length
      ? context.backend.samplers
      : dmd ? ["euler"] : twoPass ? ["er_sde"] : ["er_sde", "euler"];
    const allowedSchedulers = !twoPass && context.backend?.schedulers.length
      ? context.backend.schedulers
      : dmd ? ["moss"] : twoPass ? ["simple"] : ["beta", "simple", "moss"];
    if (values.performanceMode !== "standard") errors.performanceMode = unsupported;
    if (values.variationMode !== "stable") errors.variationMode = unsupported;
    if (!allowedSamplers.includes(values.sampler)) errors.sampler = unsupported;
    if (!allowedSchedulers.includes(values.scheduler)) errors.scheduler = unsupported;
    if (!mossSupportsLoras && values.loras.some((entry) => entry.strength !== 0)) errors.loras = unsupported;
    if (values.tiledRedrawEnabled && !values.tiledRedrawModel.trim() && !mossSupportsRedraw) errors.tiledRedrawEnabled = unsupported;
    if (values.anatomyReview) errors.anatomyReview = unsupported;
    if (Number(values.negativeGuidanceStrength) !== 0) errors.negativeGuidanceStrength = unsupported;
    if (values.visualRelayMode !== "off") errors.visualRelayMode = unsupported;
    if (context.identityEnabled) errors.identity = unsupported;
    if (context.structureControlReference) errors.structureControl = unsupported;
    if (context.styleReferenceEnabled) errors.styleReference = unsupported;
    const multiple = context.backend?.resolution.multiple ?? (twoPass ? 32 : 16);
    if (Number(values.width) % multiple || Number(values.height) % multiple) {
      errors.dimensions = `MOSS-Image-SFT dimensions must be multiples of ${multiple}.`;
    }
  } else if (context.backend && context.backend.family !== "krea2") {
    const b = context.backend;
    const unsupported = `${b.display_name} does not support this feature.`;
    if (values.performanceMode !== "standard" && !b.capabilities.includes("denoise.fast-4")) {
      errors.performanceMode = unsupported;
    }
    if (values.variationMode !== "stable" && !b.capabilities.includes("denoise.explore-8")) {
      errors.variationMode = unsupported;
    }
    if (b.samplers.length > 0 && !b.samplers.includes(values.sampler)) {
      errors.sampler = unsupported;
    }
    if (b.schedulers.length > 0 && !b.schedulers.includes(values.scheduler)) {
      errors.scheduler = unsupported;
    }
    if (!b.guidance_modes.includes("cfg") && Number(values.cfg) !== 1) {
      errors.cfg = `${b.display_name} requires CFG 1.`;
    }
    if (b.lora_formats.length === 0 && values.loras.some((entry) => entry.strength !== 0)) {
      errors.loras = unsupported;
    }
    if (values.tiledRedrawEnabled && !values.tiledRedrawModel.trim() && !b.capabilities.includes("finish.tiled-redraw")) {
      errors.tiledRedrawEnabled = unsupported;
    }
    if (values.anatomyReview && !b.capabilities.includes("review.anatomy")) {
      errors.anatomyReview = unsupported;
    }
    if (Number(values.negativeGuidanceStrength) !== 0 && !b.guidance_modes.includes("krea2_negative")) {
      errors.negativeGuidanceStrength = unsupported;
    }
    if (values.visualRelayMode !== "off" && !b.tasks.includes("visual_relay")) {
      errors.visualRelayMode = unsupported;
    }
    if (context.identityEnabled && !b.edit_modes?.includes("identity")) {
      errors.identity = unsupported;
    }
    if (context.structureControlReference && !b.tasks.includes("structure_control")) {
      errors.structureControl = unsupported;
    }
    if (context.styleReferenceEnabled && !b.tasks.includes("style_reference")) {
      errors.styleReference = unsupported;
    }
    const multiple = b.resolution.multiple;
    const usingSourceCanvas = Boolean(values.editMode && values.editUseSourceSize);
    if (!usingSourceCanvas && multiple > 1 && (Number(values.width) % multiple || Number(values.height) % multiple)) {
      errors.dimensions = `${b.display_name} dimensions must be multiples of ${multiple}.`;
    }
  }
  const editModes = context.backend?.edit_modes ?? [];
  const extraEditRefs = (values.editReferences ?? []).filter(Boolean);
  const rawEditRes = values.editResolution?.trim();
  const parsedEditRes = rawEditRes !== undefined && rawEditRes !== "" ? Number(rawEditRes) : undefined;
  const edit = values.editMode && editModes.includes(values.editMode) ? {
    source: values.editSource ?? "",
    mode: values.editMode,
    ...(extraEditRefs.length > 0 && values.editMode !== "remove_background" ? { references: extraEditRefs } : {}),
    ...(values.editMask ? { mask: values.editMask } : {}),
    ...(values.editStrength ? { strength: Number(values.editStrength) } : {}),
    ...(parsedEditRes !== undefined && Number.isFinite(parsedEditRes) ? { resolution: parsedEditRes } : {}),
    ...(values.editUseSourceSize ? { use_source_size: true } : {}),
  } : undefined;
  if (values.editMode && !editModes.includes(values.editMode)) errors.editMode = "This model does not support this edit mode.";
  if (edit && !edit.source) errors.editSource = "Upload a source image before editing.";
  const maxEditRefs = context.backend?.max_references?.edit ?? 1;
  if (edit && 1 + (edit.references?.length ?? 0) > maxEditRefs) {
    errors.editReferences = `This model supports at most ${maxEditRefs} edit reference image(s).`;
  }
  if (edit && parsedEditRes !== undefined && (!Number.isInteger(parsedEditRes) || parsedEditRes < 0 || parsedEditRes > 4096 || parsedEditRes % 32 !== 0)) {
    errors.editResolution = "Reference resolution must be 0 or a multiple of 32 up to 4096.";
  }
  if (edit?.mode === "inpaint" && !edit.mask) errors.editMask = "Inpainting requires a mask.";
  if (edit?.mask && !context.backend?.edit_mask) errors.editMask = "This model does not support edit masks.";
  if (edit?.strength !== undefined && (!Number.isFinite(edit.strength) || edit.strength < 0 || edit.strength > 1)) errors.editStrength = "Edit strength must be between 0 and 1.";
  if (edit && (control || styleReferenceEnabled || context.identityEnabled || context.structureControlReference)) errors.editMode = "Image editing cannot be combined with other reference modes.";
  const effectiveFormat: OutputFormat =
    edit?.mode === "remove_background" && context.backend?.output_alpha
      ? "png"
      : values.outputFormat;
  const hasErrors = Object.keys(errors).length > 0;
  if (hasErrors) {
    return { errors: localizeGenerationErrors(errors, locale), payload: null };
  }

  return {
    errors,
    payload: {
      prompt,
      params,
      ...(control ? { control } : {}),
      ...(edit ? { edit } : {}),
      ...(styleReferenceEnabled
        ? {
            style_reference: {
              images: styleReferences.map((reference) => reference.id),
            },
          }
        : {}),
      enhancement: enhancement!,
      output: {
        subdir: subdir ?? "",
        format: effectiveFormat,
      },
    },
  };
}

export function validateGenerationSettings(
  values: GenerationFormValues,
  locale: Locale = "en-US",
  backend?: ModelBackend,
): GenerationSettingsValidation {
  const validation = validateGenerationForm({
    ...values,
    // Prompts are not persisted in recipes, so they must never block saving
    // an otherwise reusable settings snapshot.
    prompt: "recipe settings",
  }, locale, { backend });
  const errors = { ...validation.errors };
  delete errors.prompt;
  if (!values.width.trim() || !values.height.trim()) {
    errors.dimensions =
      "Choose a framing before saving reusable settings.";
  }
  if (!values.model.trim()) {
    errors.model = "Select a model before saving reusable settings.";
  }
  if (!values.sampler) {
    errors.sampler = "Select a sampler before saving reusable settings.";
  }
  if (!values.scheduler) {
    errors.scheduler = "Select a scheduler before saving reusable settings.";
  }
  if (!values.cfg.trim()) {
    errors.cfg = "Set CFG before saving reusable settings.";
  }
  if (!values.negativeGuidanceStrength.trim()) {
    errors.negativeGuidanceStrength =
      "Set guidance strength before saving reusable settings.";
  }
  if (!values.negativeGuidanceSteps.trim()) {
    errors.negativeGuidanceSteps =
      "Set guidance steps before saving reusable settings.";
  }
  if (
    Number(values.negativeGuidanceStrength) > 0 &&
    !values.negativePrompt.trim()
  ) {
    errors.negativePrompt =
      "Add a negative prompt when negative guidance is enabled.";
  }
  if (Object.keys(errors).length > 0 || !validation.payload) {
    return {
      errors: localizeGenerationErrors(errors, locale),
      settings: null,
    };
  }
  const params = validation.payload.params ?? {};
  return {
    errors,
    settings: {
      params: {
        seed: params.seed ?? "random",
        performance_mode: values.performanceMode,
        acceleration_mode: values.accelerationMode,
        variation_mode: values.variationMode,
        ...(params.moss_workflow ? { moss_workflow: params.moss_workflow } : {}),
        ...(params.workflow && params.workflow !== "standard"
          ? { workflow: params.workflow }
          : {}),
        width: params.width ?? Number(values.width),
        height: params.height ?? Number(values.height),
        steps: params.steps ?? Number(values.steps),
        model: values.model.trim(),
        ...(params.decode_vae
          ? { decode_vae: params.decode_vae }
          : {}),
        ...(params.vae_degrid !== undefined
          ? { vae_degrid: params.vae_degrid }
          : {}),
        negative_prompt: values.negativePrompt.trim(),
        negative_guidance_strength:
          params.negative_guidance_strength ??
          Number(values.negativeGuidanceStrength),
        negative_guidance_steps:
          params.negative_guidance_steps ??
          Number(values.negativeGuidanceSteps),
        cfg: params.cfg ?? Number(values.cfg),
        sampler: values.sampler as Sampler,
        scheduler: values.scheduler as Scheduler,
        anatomy_review: values.anatomyReview,
        final_cleanup: values.finalCleanup,
        final_cleanup_strength: Number(values.finalCleanupStrength),
        restoration_mode: values.restorationMode,
        restoration_strength: Number(values.restorationStrength),
        tonal_balance: values.tonalBalance,
        prompt_style: values.promptStyle || "off",
        ...(values.promptStyle === "custom"
          ? { prompt_prefix: values.promptPrefix.trim() }
          : {}),
        visual_relay_mode:
          (params.visual_relay_mode as VisualRelayMode | undefined) ??
          values.visualRelayMode,
        ...(params.visual_relay_source_prefix !== undefined
          ? {
              visual_relay_source_prefix:
                params.visual_relay_source_prefix,
            }
          : {}),
        ...(params.visual_relay_target_prefix !== undefined
          ? {
              visual_relay_target_prefix:
                params.visual_relay_target_prefix,
            }
          : {}),
        loras: params.loras ?? [],
      },
      enhancement: validation.payload.enhancement!,
      output: {
        subdir: validation.payload.output?.subdir ?? "",
        format: validation.payload.output?.format,
      },
    },
  };
}
