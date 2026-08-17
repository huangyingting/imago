import type {
  JobSubmission,
  Sampler,
  Scheduler,
} from "../types/api";

export const MAX_PROMPT_LENGTH = 32_768;
export const MAX_DIMENSION = 4_096;
export const MAX_PIXELS = 16_777_216;
export const MAX_STEPS = 100;
export const MAX_UINT64 = 18_446_744_073_709_551_615n;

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
}

export type GenerationField = keyof GenerationFormValues | "dimensions";
export type GenerationErrors = Partial<Record<GenerationField, string>>;

export interface GenerationValidation {
  errors: GenerationErrors;
  payload: JobSubmission | null;
}

export const INITIAL_GENERATION_FORM: GenerationFormValues = {
  prompt: "",
  width: "",
  height: "",
  steps: "",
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
};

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
  if (Boolean(widthRaw) !== Boolean(heightRaw)) {
    errors.dimensions = "Width and height must be supplied together.";
  } else if (widthRaw && heightRaw) {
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
  if (stepsRaw) {
    const steps = parseInteger(
      stepsRaw,
      "steps",
      "Steps",
      errors,
    );
    if (steps !== null) {
      if (steps < 1 || steps > MAX_STEPS) {
        errors.steps = `Steps must be between 1 and ${MAX_STEPS}.`;
      } else {
        params.steps = steps;
      }
    }
  }

  const seedRaw = values.seed.trim();
  if (seedRaw) {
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
  if (model) {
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
  if (negativePrompt) {
    if (negativePrompt.length > MAX_PROMPT_LENGTH) {
      errors.negativePrompt =
        "Negative prompt must be at most 32,768 characters.";
    } else {
      params.negative_prompt = negativePrompt;
    }
  }

  const cfgRaw = values.cfg.trim();
  let cfg: number | null = null;
  if (cfgRaw) {
    cfg = parseFiniteNumber(cfgRaw, "cfg", "CFG", errors);
    if (cfg !== null) {
      if (cfg <= 0) {
        errors.cfg = "CFG must be greater than zero.";
      } else {
        params.cfg = cfg;
      }
    }
  }

  // Sent unconditionally: a checkbox has no "unset" state, so omitting it
  // would make turning the switch off unable to override a service default.
  params.anatomy_review = values.anatomyReview;
  if (values.sampler) {
    params.sampler = values.sampler;
  }
  if (values.scheduler) {
    params.scheduler = values.scheduler;
  }

  const guidanceStrengthRaw = values.negativeGuidanceStrength.trim();
  let guidanceStrength: number | null = null;
  if (guidanceStrengthRaw) {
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
  if (guidanceStepsRaw) {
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
  }

  const subdir = validateOutputSubdir(values.outputSubdir, errors);
  const hasErrors = Object.keys(errors).length > 0;
  if (hasErrors) {
    return { errors, payload: null };
  }

  const payload: JobSubmission = { prompt };
  if (Object.keys(params).length > 0) {
    payload.params = params;
  }
  if (subdir) {
    payload.output = { subdir };
  }
  return { errors, payload };
}
