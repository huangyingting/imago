import type {
  GenerationData,
  Job,
  JobSubmission,
  JobSubmitParams,
  GenerationTemplateSettings,
  LoraSelection,
  Sampler,
  Scheduler,
} from "../types/api";

export const MAX_PROMPT_LENGTH = 32_768;
export const MAX_DIMENSION = 4_096;
export const MAX_PIXELS = 16_777_216;
export const MAX_STEPS = 100;
export const MAX_UINT64 = 18_446_744_073_709_551_615n;

/**
 * The composer offers a step slider rather than a number field, so it exposes
 * the band this pipeline is actually tuned for instead of the service's own
 * 1-100 safety limit.
 */
export const MIN_COMPOSER_STEPS = 6;
export const MAX_COMPOSER_STEPS = 12;
export const DEFAULT_COMPOSER_STEPS = 8;

export const MAX_LORAS = 8;
export const MAX_LORA_STRENGTH = 4;

export function clampSteps(value: number): number {
  if (!Number.isFinite(value)) {
    return DEFAULT_COMPOSER_STEPS;
  }
  return Math.min(
    MAX_COMPOSER_STEPS,
    Math.max(MIN_COMPOSER_STEPS, Math.round(value)),
  );
}

export const SAMPLERS: readonly Sampler[] = [
  "er_sde",
  "euler",
  "euler_ancestral",
];

export const SCHEDULERS: readonly Scheduler[] = [
  "beta",
  "normal",
  "sgm_uniform",
  "simple",
];

export interface GenerationFormValues {
  prompt: string;
  width: string;
  height: string;
  steps: string;
  seed: string;
  model: string;
  negativePrompt: string;
  cfg: string;
  sampler: "" | Sampler;
  scheduler: "" | Scheduler;
  negativeGuidanceStrength: string;
  negativeGuidanceSteps: string;
  anatomyReview: boolean;
  outputSubdir: string;
  loras: LoraSelection[];
}

export type GenerationField = keyof GenerationFormValues | "dimensions";
export interface GenerationDraft {
  values: Partial<GenerationFormValues>;
  templateId: string;
}

export type GenerationErrors = Partial<Record<GenerationField, string>>;

export interface GenerationValidation {
  errors: GenerationErrors;
  payload: JobSubmission | null;
}

export interface GenerationSettingsValidation {
  errors: GenerationErrors;
  settings: GenerationTemplateSettings | null;
}

export interface GenerationRemix {
  source: string;
  values: Partial<GenerationFormValues>;
}

export interface PendingGenerationRemix extends GenerationRemix {
  token: number;
}

export const INITIAL_GENERATION_FORM: GenerationFormValues = {
  prompt: "",
  width: "",
  height: "",
  steps: String(DEFAULT_COMPOSER_STEPS),
  seed: "random",
  model: "",
  negativePrompt: "",
  cfg: "",
  sampler: "",
  scheduler: "",
  negativeGuidanceStrength: "",
  negativeGuidanceSteps: "",
  anatomyReview: false,
  outputSubdir: "",
  loras: [],
};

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

function compatibleModel(value: unknown): string | null {
  if (typeof value !== "string") {
    return null;
  }
  const model = value.trim();
  return model &&
    model.length <= 255 &&
    model !== "." &&
    model !== ".." &&
    !model.includes("/") &&
    !model.includes("\\")
    ? model
    : null;
}

function compatibleLoras(value: unknown): LoraSelection[] | null {
  if (
    !Array.isArray(value) ||
    !value.every(
      (entry: unknown): entry is LoraSelection =>
        isRecord(entry) &&
        typeof entry.name === "string" &&
        typeof entry.strength === "number",
    )
  ) {
    return null;
  }
  return validateLoras(value, {});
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
  const positive =
    typeof prompt?.positive === "string" ? prompt.positive.trim() : "";
  if (!positive || positive.length > MAX_PROMPT_LENGTH) {
    return null;
  }

  const values: Partial<GenerationFormValues> = {
    prompt: positive,
    // Experimental anatomy screening must never be re-enabled implicitly by
    // historical metadata.
    anatomyReview: false,
  };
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

  const steps = compatibleInteger(base?.steps, 1, MAX_STEPS);
  if (steps !== null) {
    values.steps = String(clampSteps(steps));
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

  const model = compatibleModel(models?.diffusion);
  if (model !== null) {
    values.model = model;
  }
  const loras = compatibleLoras(models?.loras);
  if (loras !== null) {
    values.loras = loras;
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

  return { source, values };
}

/**
 * Rebuilds a job's original submission so a failed render can be retried
 * byte-for-byte instead of being retyped.
 */
export function jobResubmission(job: Job): JobSubmission | null {
  const prompt = job.request.prompt.trim();
  if (!prompt || prompt.length > MAX_PROMPT_LENGTH) {
    return null;
  }
  const submission: JobSubmission = { prompt };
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
  const subdir = job.request.output?.subdir;
  if (subdir) {
    submission.output = { subdir };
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
  const values: Partial<GenerationFormValues> = {
    prompt,
    // Experimental anatomy screening must never be re-enabled implicitly.
    anatomyReview: false,
  };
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
  const width = compatibleInteger(requested?.width, 1, MAX_DIMENSION);
  const height = compatibleInteger(requested?.height, 1, MAX_DIMENSION);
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
  const steps = compatibleInteger(requested?.steps, 1, MAX_STEPS);
  if (steps !== null) {
    values.steps = String(clampSteps(steps));
  }
  const seed = compatibleSeed(requested?.seed);
  if (seed !== null) {
    values.seed = seed;
  }
  const cfg = requested?.cfg ?? job.effective?.params.cfg;
  if (typeof cfg === "number" && Number.isFinite(cfg) && cfg > 0) {
    values.cfg = String(cfg);
  }
  if ((SAMPLERS as readonly unknown[]).includes(requested?.sampler)) {
    values.sampler = requested?.sampler as Sampler;
  }
  if ((SCHEDULERS as readonly unknown[]).includes(requested?.scheduler)) {
    values.scheduler = requested?.scheduler as Scheduler;
  }
  const model = compatibleModel(requested?.model);
  if (model !== null) {
    values.model = model;
  }
  const loras = compatibleLoras(requested?.loras);
  if (loras !== null) {
    values.loras = loras;
  }
  const subdir = job.request.output?.subdir;
  if (typeof subdir === "string" && subdir) {
    values.outputSubdir = subdir;
  }
  return { source: `job ${job.id.slice(0, 8)}`, values };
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
      name === "." ||
      name === ".." ||
      name.includes("/") ||
      name.includes("\\")
    ) {
      errors.loras = "Use a LoRA filename, not a path.";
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
  }
  return stack.map((entry) => ({
    name: entry.name.trim(),
    strength: entry.strength,
  }));
}

export function validateGenerationForm(
  values: GenerationFormValues,
): GenerationValidation {
  const errors: GenerationErrors = {};
  const prompt = values.prompt.trim();
  const params: NonNullable<JobSubmission["params"]> = {};

  if (!prompt) {
    errors.prompt = "Enter a prompt to generate an image.";
  } else if (prompt.length > MAX_PROMPT_LENGTH) {
    errors.prompt = `Prompt must be at most ${MAX_PROMPT_LENGTH.toLocaleString()} characters.`;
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
      if (steps < MIN_COMPOSER_STEPS || steps > MAX_COMPOSER_STEPS) {
        errors.steps =
          `Steps must be between ${MIN_COMPOSER_STEPS} and ` +
          `${MAX_COMPOSER_STEPS}.`;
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
    if (
      model.length > 255 ||
      model === "." ||
      model === ".." ||
      model.includes("/") ||
      model.includes("\\")
    ) {
      errors.model = "Use a checkpoint ID or filename, not a path.";
    } else {
      params.model = model;
    }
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
  }

  const loras = validateLoras(values.loras, errors);
  if (loras !== null) {
    params.loras = loras;
  }

  const subdir = validateOutputSubdir(values.outputSubdir, errors);
  const hasErrors = Object.keys(errors).length > 0;
  if (hasErrors) {
    return { errors, payload: null };
  }

  return {
    errors,
    payload: {
      prompt,
      params,
      output: { subdir: subdir ?? "" },
    },
  };
}

export function validateGenerationSettings(
  values: GenerationFormValues,
): GenerationSettingsValidation {
  const validation = validateGenerationForm({
    ...values,
    // A recipe may intentionally leave the prompt empty. Parameter
    // validation should not invent a prompt requirement.
    prompt: values.prompt.trim() || "recipe settings",
  });
  const errors = { ...validation.errors };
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
    return { errors, settings: null };
  }
  const params = validation.payload.params ?? {};
  return {
    errors,
    settings: {
      params: {
        seed: params.seed ?? "random",
        width: params.width ?? Number(values.width),
        height: params.height ?? Number(values.height),
        steps: params.steps ?? Number(values.steps),
        model: values.model.trim(),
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
        loras: values.loras.map((entry) => ({ ...entry })),
      },
      output: {
        subdir: validation.payload.output?.subdir ?? "",
      },
    },
  };
}
