import type {
  ComposerLimits,
  EnhancementSettings,
  JobReferences,
  JobSubmission,
  LoraSelection,
  NumericRange,
  OutputFormat,
  VisualRelayMode,
  Sampler,
  Scheduler,
  ModelBackend,
  PromptStyleOption,
} from "../../types/api";
import type { Locale } from "../../i18n";
import {
  composerWorkflow,
  stepPolicy,
  supportsLoras,
  offersFinishStage,
} from "./capabilities";
import {
  expectedOutputSize,
  offeredPromptStyle,
  outputSizeRules,
  type GenerationErrors,
  type GenerationField,
  type GenerationFormValues,
  type GenerationSettingsValidation,
  type GenerationValidation,
  type GenerationValidationContext,
} from "./form";
import {
  maskRole,
  panelImageLimit,
  panelImages,
  referenceMode,
  referenceModeForTask,
  styleReferenceSettings,
} from "./references";
import { compatibleModel, compatibleVisualRelayMode } from "./remix";
import { localizeGenerationErrors } from "./errors";

/** The limit on each kind of model ID's ``/``-separated parts. */
const MAX_ID_PARTS = {
  model: "max_model_id_parts",
  lora: "max_lora_id_parts",
  decodeVae: "max_decode_vae_id_parts",
} as const;

/** Whether ``id`` is not a model ID of ``kind`` the service accepts: a path,
 * or, once the service's limits are known, too long or with too many parts. */
function invalidModelId(
  id: string,
  limits: ComposerLimits | undefined,
  kind: keyof typeof MAX_ID_PARTS = "model",
): boolean {
  return compatibleModel(id) === null || (
    limits !== undefined && (
      id.length > limits.max_model_id_length ||
      id.split("/").length > limits[MAX_ID_PARTS[kind]]
    )
  );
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

/** Whether ``value`` lies outside a bound the service publishes. */
function outOfRange(value: number, range: NumericRange): boolean {
  return value < range.min || (range.max !== undefined && value > range.max);
}

function rangeError(label: string, range: NumericRange): string {
  return range.max === undefined
    ? `${label} must be at least ${range.min}.`
    : `${label} must be between ${range.min} and ${range.max}.`;
}

function validateOutputSubdir(
  raw: string,
  errors: GenerationErrors,
  limits?: ComposerLimits,
): string | null {
  const value = raw.trim();
  if (!value) {
    return null;
  }
  if (limits && value.length > limits.max_output_subdir_length) {
    errors.outputSubdir =
      `Output subdirectory must be at most ${limits.max_output_subdir_length.toLocaleString("en-US")} characters.`;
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

/** Checks a LoRA stack; the service's ``limits`` bound its size, strengths
 * and triggers once they are known. */
export function validateLoras(
  stack: LoraSelection[],
  errors: GenerationErrors,
  limits?: ComposerLimits,
): LoraSelection[] | null {
  if (limits && stack.length > limits.max_loras) {
    errors.loras = `Use at most ${limits.max_loras} LoRAs.`;
    return null;
  }
  const seen = new Set<string>();
  for (const entry of stack) {
    const name = entry.name.trim();
    if (!name || invalidModelId(name, limits, "lora")) {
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
      (limits && Math.abs(entry.strength) > limits.max_lora_strength)
    ) {
      errors.loras = limits
        ? `LoRA strength must be between -${limits.max_lora_strength} and ` +
          `${limits.max_lora_strength}.`
        : "LoRA strength must be a finite number.";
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
      if (!normalized || (limits && trigger.length > limits.max_prompt_length)) {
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

/** Checks the enhancement stages; the service's ``limits`` bound their
 * values once they are known. */
function validateEnhancement(
  values: GenerationFormValues,
  errors: GenerationErrors,
  limits?: ComposerLimits,
  redrawBackend?: ModelBackend,
): EnhancementSettings | null {
  const bounds = limits?.enhancement;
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
  /** One of the service's ``choices``, once they are known. */
  const choice = (
    field: keyof GenerationFormValues,
    label: string,
    choices: readonly string[] | undefined,
  ): string | null => {
    const value = requiredText(field, label);
    if (value !== null && choices && !choices.includes(value)) {
      errors[field] = `${label} must be one of: ${choices.join(", ")}.`;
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
    if (invalidModelId(value, limits)) {
      errors[field] = `${label} must be a model ID, not a path.`;
      return null;
    }
    return value;
  };
  const number = (
    field: keyof GenerationFormValues,
    label: string,
    range?: NumericRange,
    integer = false,
  ): number | null => {
    const raw = String(values[field]);
    const parsed = integer
      ? parseInteger(raw, field, label, errors)
      : parseFiniteNumber(raw, field, label, errors);
    if (parsed === null) return null;
    if (range && outOfRange(parsed, range)) {
      errors[field] = rangeError(label, range);
      return null;
    }
    return parsed;
  };
  const seed = (
    field: keyof GenerationFormValues,
    label: string,
    maximum: bigint | undefined,
  ): string | null => {
    const raw = String(values[field]).trim();
    if (!/^\d+$/.test(raw)) {
      errors[field] = `${label} must be an unsigned integer.`;
      return null;
    }
    if (maximum !== undefined && BigInt(raw) > maximum) {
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
    { min: 0.01 },
  );
  // The service bounds redraw steps only from below.
  const tiledSteps = number(
    "tiledRedrawSteps",
    "Tiled redraw steps",
    { min: 1 },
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
    bounds?.tiled_redraw.denoise,
  );
  const tiledCfg = number(
    "tiledRedrawCfg",
    "Tiled redraw CFG",
    bounds?.tiled_redraw.cfg,
  );
  const tiledTraversal = choice(
    "tiledRedrawTraversal",
    "Tiled redraw traversal",
    bounds?.tiled_redraw.traversals,
  );
  const tiledSeedRaw = values.tiledRedrawSeed.trim();
  const tiledSeed = tiledSeedRaw.toLowerCase() === "random"
    ? "random"
    : seed("tiledRedrawSeed", "Tiled redraw seed", limits && BigInt(limits.max_seed));
  const colorMethod = requiredText(
    "colorMatchMethod",
    "ColorMatch method",
  );
  const colorStrength = number(
    "colorMatchStrength",
    "ColorMatch strength",
    bounds?.color_match.strength,
  );
  const seedvr2Model = model("seedvr2Model", "SeedVR2 model");
  // The service requires positive SeedVR2 sizes and bounds them no further.
  const seedvr2Resolution = number(
    "seedvr2Resolution",
    "SeedVR2 target",
    { min: 1 },
    true,
  );
  const seedvr2MaxResolution = number(
    "seedvr2MaxResolution",
    "SeedVR2 maximum",
    { min: 1 },
    true,
  );
  const seedvr2Correction = requiredText(
    "seedvr2ColorCorrection",
    "SeedVR2 color correction",
  );
  const seedvr2Seed = seed(
    "seedvr2Seed",
    "SeedVR2 seed",
    bounds && BigInt(bounds.seedvr2.seed.max),
  );
  const blendModel = model("blendUpscaleModel", "Blend upscaler");
  const blendRefiner = model(
    "blendRefinerModel",
    "Blend refiner",
    true,
  );
  const blendFactor = number("blendFactor", "Blend strength", bounds?.blend.factor);
  const blendMode = requiredText("blendMode", "Blend mode");
  const directModel = model("modelUpscaleModel", "Direct upscaler");
  const directResolution = number(
    "modelUpscaleResolution",
    "Model upscale target",
    bounds?.model_upscale.resolution,
    true,
  );
  const dlss5 = bounds?.dlss5;
  const dlss5Intensity = number("dlss5Intensity", "DLSS 5 intensity", dlss5?.intensity);
  const dlss5Position = choice("dlss5Position", "DLSS 5 position", dlss5?.positions);
  const dlss5Style = number("dlss5Style", "DLSS 5 style", dlss5?.style, true);
  const dlss5Tone = number("dlss5Tone", "DLSS 5 tone", dlss5?.tone);
  const dlss5Structure = number("dlss5Structure", "DLSS 5 structure", dlss5?.structure);
  const dlss5Skin = number("dlss5Skin", "DLSS 5 skin response", dlss5?.skin);
  const dlss5Seed = values.dlss5Seed.trim().toLowerCase() === "generation"
    ? "generation"
    : seed("dlss5Seed", "DLSS 5 seed", dlss5 && BigInt(dlss5.seed.max));
  if (
    values.modelUpscaleEnabled &&
    (values.tiledRedrawEnabled || values.seedvr2Enabled || values.blendEnabled)
  ) {
    errors.modelUpscaleEnabled =
      "Model upscale cannot be combined with tiled redraw, SeedVR2, or blend.";
  }
  // DLSS 5 before upscaling runs on the base image.
  const dlssSize = values.dlss5Position === "before-upscale"
    ? { width: Number(values.width), height: Number(values.height) }
    : expectedOutputSize(values, outputSizeRules(limits, redrawBackend));
  if (
    limits && values.dlss5Enabled && Number(values.dlss5Intensity) > 0 &&
    dlssSize && Math.min(dlssSize.width, dlssSize.height) < limits.min_dlss5_input_side
  ) {
    errors.dlss5Enabled =
      `DLSS 5 needs at least ${limits.min_dlss5_input_side} pixels on each input side.`;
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
        { min: 1 },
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
    tiledCfg === null ||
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
    dlss5Position === null ||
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
      position: dlss5Position,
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
      // Always explicit: an omitted list makes the server keep the default
      // recipe's Refine LoRAs, so clearing the stack must send [].
      loras: values.tiledRedrawLoras.map((entry) => ({
        name: entry.name,
        strength: entry.strength,
        triggers: [...(entry.triggers ?? [])],
        ...(entry.trigger_disabled ? { trigger_disabled: true } : {}),
      })),
      upscale_model: tiledModel,
      upscale_by: tiledUpscale,
      steps: tiledSteps,
      sampler: tiledSampler,
      scheduler: tiledScheduler,
      denoise: tiledDenoise,
      cfg: tiledCfg,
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

/** The task whose pixel budget a request's canvas falls under, the way the
 * service picks it: visual relay, else the active reference mode's task. */
function canvasTask(
  values: GenerationFormValues,
  context: GenerationValidationContext,
): string | null {
  if (values.visualRelayMode !== "off") return "visual_relay";
  if (context.structureControlReference) return "structure_control";
  if (context.styleReferenceEnabled) return "style_reference";
  return referenceMode(context.backend, values.editMode)?.task ?? null;
}

/** What the selected model's published resolution policy rejects about a
 * ``width`` x ``height`` canvas for ``task``, if anything. */
function canvasError(
  backend: ModelBackend,
  width: number,
  height: number,
  task: string | null,
): string | null {
  const { display_name: name, resolution: policy } = backend;
  const pixels = width * height;
  if (width % policy.multiple || height % policy.multiple) {
    return `${name} dimensions must be multiples of ${policy.multiple}.`;
  }
  if (Math.min(width, height) < policy.min_dimension) {
    return `${name} dimensions must be at least ${policy.min_dimension.toLocaleString("en-US")} px.`;
  }
  if (Math.max(width, height) > policy.max_dimension) {
    return `${name} dimensions cannot exceed ${policy.max_dimension.toLocaleString("en-US")} px.`;
  }
  if (pixels > policy.max_pixels) {
    return `${name} canvas cannot exceed ${policy.max_pixels.toLocaleString("en-US")} pixels.`;
  }
  if (policy.max_aspect !== null && Math.max(width, height) / Math.min(width, height) > policy.max_aspect) {
    return `${name} aspect ratio must be at most ${policy.max_aspect}:1.`;
  }
  const limit = task ? policy.task_max_pixels[task] : undefined;
  if (limit !== undefined && pixels > limit) {
    const budget = limit.toLocaleString("en-US");
    if (task === "visual_relay") {
      return `Visual Relay target must not exceed ${budget} pixels; use SeedVR2 for larger output.`;
    }
    if (task === "structure_control") {
      return `Structure-controlled target must not exceed ${budget} pixels; use SeedVR2 for larger output.`;
    }
    return `${name} cannot render this canvas above ${budget} pixels; use SeedVR2 for larger output.`;
  }
  return null;
}

/** The prompt rule alone (untranslated), which a queued line also meets
 * when the rest of the form validated with another line. */
export function promptError(
  prompt: string,
  editMode: string | undefined,
  context: GenerationValidationContext,
): string | undefined {
  // A mode that supplies its own prompt runs without one.
  if (!prompt && !referenceMode(context.backend, editMode)?.default_prompt) {
    return "Enter a prompt to generate an image.";
  }
  if (context.limits && prompt.length > context.limits.max_prompt_length) {
    return `Prompt must be at most ${context.limits.max_prompt_length.toLocaleString("en-US")} characters.`;
  }
  return undefined;
}

export function validateGenerationForm(
  values: GenerationFormValues,
  locale: Locale = "en-US",
  context: GenerationValidationContext = {},
): GenerationValidation {
  // Every family rule below reads descriptor fields; ``backend`` is the
  // service's description, or a name-based stand-in before it loads.
  const backend = context.backend;
  const limits = context.limits;
  const errors: GenerationErrors = {};
  const prompt = values.prompt.trim();
  const params: NonNullable<JobSubmission["params"]> = {};
  let control: JobReferences | undefined;

  const promptProblem = promptError(prompt, values.editMode, context);
  if (promptProblem) errors.prompt = promptProblem;

  params.acceleration_mode = values.accelerationMode;
  const workflow = values.workflow || "standard";
  const workflowOption = composerWorkflow(backend, workflow);
  const sampling = stepPolicy(backend, workflow);
  if (backend && !backend.workflows.includes(workflow)) {
    errors.workflow = "Choose a workflow the selected model offers.";
  }
  if (workflow !== "standard" || (backend?.workflows.length ?? 0) > 1) params.workflow = workflow;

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
      // An edit on the source canvas renders at the size the service
      // derives from the source image, so only the selected model's policy
      // for a requested canvas applies here.
      const usingSourceCanvas = Boolean(values.editMode && values.editUseSourceSize);
      const problem = width < 1 || height < 1
        ? "Dimensions must be greater than zero."
        : backend && !usingSourceCanvas
          ? canvasError(backend, width, height, canvasTask(values, context))
          : null;
      if (problem) {
        errors.dimensions = problem;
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
      // Ranges are published per model; without a description only the
      // service's own bound applies.
      const maximum = sampling.maximum ?? limits?.max_steps;
      if (steps < sampling.minimum || (maximum !== undefined && steps > maximum)) {
        errors.steps = maximum === undefined
          ? `Steps must be at least ${sampling.minimum}.`
          : `Steps must be between ${sampling.minimum} and ${maximum}.`;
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
      errors.seed = "Seed must be “random” or an unsigned integer.";
    } else {
      try {
        const seed = BigInt(seedRaw);
        const maxSeed = limits && BigInt(limits.max_seed);
        if (maxSeed !== undefined && seed > maxSeed) {
          errors.seed = `Seed must not exceed ${maxSeed.toLocaleString("en-US")}.`;
        } else {
          params.seed = seed;
        }
      } catch {
        errors.seed = "Seed must be “random” or an unsigned integer.";
      }
    }
  }

  const model = values.model.trim();
  if (!model) {
    errors.model = "Select a model.";
  } else if (invalidModelId(model, limits)) {
    errors.model = "Use a checkpoint ID or filename, not a path.";
  } else {
    params.model = model;
  }
  const decodeVae = values.decodeVae?.trim() ?? "";
  if (decodeVae) {
    if (backend && !backend.features.includes("decode_vae")) {
      errors.decodeVae = `${backend.display_name} does not support a separate decode VAE.`;
    } else if (invalidModelId(decodeVae, limits, "decodeVae")) {
      errors.decodeVae = "Use a checkpoint ID or filename, not a path.";
    } else if (
      // The service lists the decode VAEs compatible with this model.
      backend &&
      !backend.decode_vaes.includes(decodeVae)
    ) {
      errors.decodeVae = `${backend.display_name} does not support this decode VAE.`;
    } else {
      params.decode_vae = decodeVae;
    }
  }
  if (backend ? backend.backend_params.includes("vae_degrid") : true) {
    params.vae_degrid = values.vaeDegrid;
  }
  if (backend && backend.backend_params.includes("magic_prompt")) {
    params.magic_prompt = values.magicPrompt;
  }
  if (backend && backend.backend_params.includes("snapback")) {
    params.snapback = values.snapback;
  }
  if (backend && sampling.distilled) {
    const protocol = `${backend.display_name} requires ${sampling.fixedSteps} steps and CFG ${sampling.fixedCfg}, without negative prompts.`;
    if (Number(values.steps) !== sampling.fixedSteps) errors.steps = protocol;
    if (Number(values.cfg) !== sampling.fixedCfg) errors.cfg = protocol;
    if (values.negativePrompt.trim()) errors.negativePrompt = protocol;
  }

  const negativePrompt = values.negativePrompt.trim();
  if (limits && negativePrompt.length > limits.max_prompt_length) {
    errors.negativePrompt =
      `Negative prompt must be at most ${limits.max_prompt_length.toLocaleString("en-US")} characters.`;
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
  if (sampling.fixedWorkflow?.cfg != null && cfg !== null && cfg !== sampling.fixedWorkflow.cfg) {
    errors.cfg = "This workflow uses a fixed CFG.";
  }

  params.final_cleanup = values.finalCleanup;
  params.restoration_mode = values.restorationMode;
  params.tonal_balance = values.tonalBalance;
  const promptStyle = offeredPromptStyle(values.promptStyle, context.promptStyles);
  params.prompt_style = promptStyle;
  if (promptStyle === "custom") {
    const prefix = values.promptPrefix.trim();
    if (limits && prefix.length > limits.max_prompt_prefix_length) {
      errors.promptPrefix =
        `Custom prefix must be at most ${limits.max_prompt_prefix_length.toLocaleString("en-US")} characters.`;
    } else {
      params.prompt_prefix = prefix;
    }
  }
  const visualRelayMode = compatibleVisualRelayMode(
    values.visualRelayMode,
  );
  if (
    visualRelayMode === null
    || (visualRelayMode !== "off" && backend && !backend.visual_relay_modes.includes(visualRelayMode))
  ) {
    errors.visualRelayMode =
      "Choose a Visual Relay mode.";
  } else {
    params.visual_relay_mode = visualRelayMode;
    if (visualRelayMode !== "off") {
      const sourcePrefix = values.visualRelaySourcePrefix.trim();
      const targetPrefix = values.visualRelayTargetPrefix.trim();
      const prefixLimit = limits?.max_visual_relay_prefix_length;
      if (prefixLimit !== undefined && sourcePrefix.length > prefixLimit) {
        errors.visualRelaySourcePrefix =
          `Visual Relay source instructions must be at most ` +
          `${prefixLimit.toLocaleString("en-US")} characters.`;
      } else {
        params.visual_relay_source_prefix = sourcePrefix;
      }
      if (prefixLimit !== undefined && targetPrefix.length > prefixLimit) {
        errors.visualRelayTargetPrefix =
          `Visual Relay target instructions must be at most ` +
          `${prefixLimit.toLocaleString("en-US")} characters.`;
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
    if (limits && outOfRange(finalCleanupStrength, limits.final_cleanup_strength)) {
      errors.finalCleanupStrength =
        rangeError("Final cleanup strength", limits.final_cleanup_strength);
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
  if (limits && !limits.restoration_modes.includes(values.restorationMode)) {
    errors.restorationMode = "Choose a supported restoration mode.";
  }
  if (restorationStrength !== null) {
    if (limits && outOfRange(restorationStrength, limits.restoration_strength)) {
      errors.restorationStrength =
        rangeError("Restoration strength", limits.restoration_strength);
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
      if (limits && outOfRange(guidanceStrength, limits.negative_guidance_strength)) {
        errors.negativeGuidanceStrength =
          rangeError("Negative guidance strength", limits.negative_guidance_strength);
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
      if (guidanceSteps < 1 || (limits && guidanceSteps > limits.max_steps)) {
        errors.negativeGuidanceSteps = limits
          ? `Negative guidance steps must be between 1 and ${limits.max_steps}.`
          : "Negative guidance steps must be at least 1.";
      } else {
        params.negative_guidance_steps = guidanceSteps;
      }
    }
  }

  if (guidanceStrength !== null && guidanceStrength > 0) {
    if (limits && cfg !== null && cfg !== limits.negative_guidance_cfg) {
      errors.cfg = `CFG must be ${limits.negative_guidance_cfg} when negative guidance is enabled.`;
    }
    const selectedPromptStyle = context.promptStyles?.find(
      (item) => item.id === offeredPromptStyle(values.promptStyle, context.promptStyles),
    );
    if (!negativePrompt && !selectedPromptStyle?.negative_append?.trim()) {
      errors.negativePrompt =
        "Add a negative prompt when negative guidance is enabled.";
    }
    if (workflowOption?.unsupported?.includes("negative_guidance")) {
      errors.negativeGuidanceStrength =
        "This workflow does not support negative guidance.";
    }
  }

  const supportsPromptAdherence = !backend || backend.features.includes("prompt_adherence");
  const promptAdherenceDisabled = Boolean(
    workflowOption?.unsupported?.includes("prompt_adherence") ||
      values.visualRelayMode !== "off" ||
      context.structureControlReference ||
      context.styleReferenceEnabled === true,
  );
  if (supportsPromptAdherence) {
    if (promptAdherenceDisabled) {
      params.prompt_adherence_strength = 0;
    } else {
      const promptAdherenceRaw = values.promptAdherenceStrength.trim();
      if (!promptAdherenceRaw) {
        if (backend?.features.includes("prompt_adherence")) {
          errors.promptAdherenceStrength = "Set prompt adherence strength.";
        }
      } else {
        const promptAdherenceStrength = parseFiniteNumber(
          promptAdherenceRaw,
          "promptAdherenceStrength",
          "Prompt adherence",
          errors,
        );
        if (promptAdherenceStrength !== null) {
          if (limits && outOfRange(promptAdherenceStrength, limits.prompt_adherence_strength)) {
            errors.promptAdherenceStrength =
              rangeError("Prompt adherence", limits.prompt_adherence_strength);
          } else {
            params.prompt_adherence_strength = promptAdherenceStrength;
          }
        }
      }
    }
  }

  // The tasks the model renders without classifier-free guidance hold CFG at 1.
  const cfgFree = (task: string) =>
    cfg !== null && cfg !== 1 && Boolean(backend?.cfg_free_tasks.includes(task));
  if (values.visualRelayMode !== "off") {
    if (cfgFree("visual_relay")) {
      errors.cfg = "Visual Relay requires CFG 1.";
    }
    if (guidanceStrength !== null && guidanceStrength > 0) {
      errors.negativeGuidanceStrength =
        "Visual Relay does not support negative guidance.";
    }
    if (values.tiledRedrawEnabled) {
      errors.tiledRedrawEnabled =
        "Visual Relay does not support tiled redraw.";
    }
  }

  const structureReference = context.structureControlReference;
  if (structureReference) {
    if (!context.structureControlAvailable) {
      errors.structureControl =
        "Structure control is unavailable on this worker.";
    }
    if (limits && !new RegExp(limits.reference_id_pattern).test(structureReference.id)) {
      errors.structureControl = "Upload the structure reference again.";
    }
    const structureMode = referenceModeForTask(context.backend, "structure_control");
    if (structureMode && !(structureMode.variants.length ? structureMode.variants : [""]).includes(values.structureControlMode)) {
      errors.structureControl = "Choose a structure control mode this model offers.";
    }
    const structureStrength = parseFiniteNumber(
      values.structureControlStrength.trim(),
      "structureControlStrength",
      "Structure strength",
      errors,
    );
    if (structureStrength !== null) {
      // The selected model declares the strength range of its mode.
      const range = structureMode?.strength;
      if (range && (structureStrength < range[0] || structureStrength > range[1])) {
        errors.structureControlStrength =
          `Structure strength must be between ${range[0]} and ${range[1]}.`;
      } else if (structureMode) {
        control = {
          mode: structureMode.id,
          images: panelImages(structureMode, [structureReference.id]),
          variant: values.structureControlMode,
          strength: structureStrength,
        };
      } else {
        errors.structureControl ??= "This model does not offer structure control.";
      }
    }
    if (values.visualRelayMode !== "off") {
      errors.structureControl =
        "Structure control cannot be combined with Visual Relay.";
    }
    if (cfgFree("structure_control")) {
      errors.cfg = "Structure control requires CFG 1.";
    }
    if (guidanceStrength !== null && guidanceStrength > 0) {
      errors.negativeGuidanceStrength =
        "Structure control does not support negative guidance.";
    }
    if (values.tiledRedrawEnabled) {
      errors.tiledRedrawEnabled =
        "Structure control does not support tiled redraw.";
    }
  }

  const loras = validateLoras(values.loras, errors, limits);
  if (loras !== null) {
    params.loras = loras;
  }
  const styleReferenceEnabled = context.styleReferenceEnabled === true;
  const styleReferences = context.styleReferences ?? [];
  if (styleReferenceEnabled) {
    if (!context.styleReferenceAvailable) {
      errors.styleReference =
        "Style Reference is unavailable on this worker.";
    } else if (styleReferences.length < 1) {
      errors.styleReference = "Add a Style Reference image.";
    } else if (
      styleReferences.length > (context.styleReferenceMaxImages ?? Number.POSITIVE_INFINITY)
    ) {
      errors.styleReference = "Too many Style Reference images for the selected model.";
    } else if (
      styleReferences.some(
        (reference) => limits !== undefined && !new RegExp(limits.reference_id_pattern).test(reference.id),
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
    if (control !== undefined || visualRelayMode !== "off") {
      errors.styleReference =
        "Style Reference cannot be combined with another image-guidance mode.";
    }
    const style = styleReferenceSettings(context.backend);
    if (style.workflow !== undefined && workflow !== style.workflow) {
      errors.workflow = "Style Reference uses the Standard workflow.";
    }
    if (style.steps !== undefined && Number(values.steps) !== style.steps) {
      errors.steps = `Style Reference requires exactly ${style.steps} base-render steps.`;
    }
    if (style.cfg !== undefined && cfg !== style.cfg) {
      errors.cfg = `Style Reference requires CFG ${style.cfg}.`;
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
    if (values.tiledRedrawEnabled) {
      errors.tiledRedrawEnabled =
        "Style Reference does not support tiled redraw.";
    }
  }
  if (
    workflowOption?.creative_adapters === false &&
    loras !== null &&
    loras.length > 0
  ) {
    errors.loras = "This workflow uses the base model without LoRAs.";
  }

  const subdir = validateOutputSubdir(values.outputSubdir, errors, limits);
  const outputFormat = values.outputFormat;
  if (!outputFormat) {
    errors.outputFormat = "Output format is required.";
  } else if (limits && !limits.output_formats.includes(outputFormat)) {
    errors.outputFormat = `Output format must be one of: ${limits.output_formats.join(", ")}.`;
  }
  const enhancement = validateEnhancement(values, errors, limits, context.redrawBackend);
  if (backend) {
    const b = backend;
    const unsupported = `${b.display_name} does not support this feature.`;
    // A fixed workflow pins its own sampler and scheduler.
    const fixedWorkflow = sampling.fixedWorkflow;
    const samplers = fixedWorkflow?.sampler ? [fixedWorkflow.sampler] : b.samplers;
    const schedulers = fixedWorkflow?.scheduler ? [fixedWorkflow.scheduler] : b.schedulers;
    if (samplers.length > 0 && !samplers.includes(values.sampler)) {
      errors.sampler = unsupported;
    }
    if (schedulers.length > 0 && !schedulers.includes(values.scheduler)) {
      errors.scheduler = unsupported;
    }
    if (!b.guidance_modes.includes("cfg") && Number(values.cfg) !== 1) {
      errors.cfg ??= `${b.display_name} requires CFG 1.`;
    }
    if (!supportsLoras(b) && values.loras.some((entry) => entry.strength !== 0)) {
      errors.loras = unsupported;
    }
    if (values.tiledRedrawEnabled && !values.tiledRedrawModel.trim() && !offersFinishStage(b, "tiled-redraw")) {
      errors.tiledRedrawEnabled = unsupported;
    }
    if (Number(values.negativeGuidanceStrength) !== 0 && !b.features.includes("negative_guidance")) {
      errors.negativeGuidanceStrength = unsupported;
    }
    if (values.visualRelayMode !== "off" && !b.tasks.includes("visual_relay")) {
      errors.visualRelayMode = unsupported;
    }
    if (context.structureControlReference && !b.tasks.includes("structure_control")) {
      errors.structureControl = unsupported;
    }
    if (context.styleReferenceEnabled && !b.tasks.includes("style_reference")) {
      errors.styleReference = unsupported;
    }
  }
  // The edit panel's images fill the roles the selected mode declares.
  const editMode = referenceMode(context.backend, values.editMode);
  const editImages = [values.editSource ?? "", ...(values.editReferences ?? []).filter(Boolean)];
  const rawEditRes = values.editResolution?.trim();
  const parsedEditRes = rawEditRes !== undefined && rawEditRes !== "" ? Number(rawEditRes) : undefined;
  const editStrength = values.editStrength ? Number(values.editStrength) : undefined;
  const edit: JobReferences | undefined = editMode ? {
    mode: editMode.id,
    images: panelImages(editMode, editImages.filter(Boolean), values.editMask || undefined),
    ...(editMode.strength && editStrength !== undefined ? { strength: editStrength } : {}),
    ...(editMode.source_canvas && parsedEditRes !== undefined && Number.isFinite(parsedEditRes) ? { resolution: parsedEditRes } : {}),
    ...(editMode.source_canvas && values.editUseSourceSize ? { use_source_size: true } : {}),
  } : undefined;
  if (values.editMode && !editMode) errors.editMode = "This model does not support this edit mode.";
  if (editMode && !values.editSource) errors.editSource = "Upload a source image before editing.";
  const maxEditRefs = panelImageLimit(editMode);
  if (editMode && editImages.filter(Boolean).length > maxEditRefs) {
    errors.editReferences = `This model supports at most ${maxEditRefs} edit reference image(s).`;
  }
  const referenceResolution = limits?.reference_resolution;
  if (edit && parsedEditRes !== undefined) {
    if (!Number.isInteger(parsedEditRes)) {
      errors.editResolution = "Reference resolution must be a whole number.";
    } else if (
      referenceResolution &&
      (outOfRange(parsedEditRes, referenceResolution) ||
        parsedEditRes % referenceResolution.multiple !== 0)
    ) {
      errors.editResolution =
        `Reference resolution must be ${referenceResolution.min} or a multiple of ` +
        `${referenceResolution.multiple} up to ${referenceResolution.max}.`;
    }
  }
  const editMask = maskRole(editMode);
  if (editMask && editMask.min > 0 && !values.editMask) errors.editMask = "This edit mode requires a mask.";
  if (editMode?.strength && editStrength !== undefined
    && (!Number.isFinite(editStrength) || editStrength < editMode.strength[0] || editStrength > editMode.strength[1])) {
    errors.editStrength = `Edit strength must be between ${editMode.strength[0]} and ${editMode.strength[1]}.`;
  }
  if (edit && (control || styleReferenceEnabled || context.structureControlReference)) errors.editMode = "Image editing cannot be combined with other reference modes.";
  const effectiveFormat: OutputFormat =
    editMode?.alpha_output && context.backend?.output_alpha && limits
      ? limits.alpha_output_format
      : outputFormat!;
  const styleMode = referenceModeForTask(context.backend, "style_reference");
  if (styleReferenceEnabled && !styleMode) {
    errors.styleReference = "This model does not offer Style Reference.";
  }
  const hasErrors = Object.keys(errors).length > 0;
  if (hasErrors) {
    return { errors: localizeGenerationErrors(errors, locale), payload: null };
  }

  return {
    errors,
    payload: {
      prompt,
      params,
      ...(control ? { references: control } : {}),
      ...(edit ? { references: edit } : {}),
      ...(styleReferenceEnabled && styleMode
        ? {
            references: {
              mode: styleMode.id,
              images: panelImages(styleMode, styleReferences.map((reference) => reference.id)),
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
  limits?: ComposerLimits,
  redrawBackend?: ModelBackend,
  promptStyles?: readonly PromptStyleOption[],
): GenerationSettingsValidation {
  const validation = validateGenerationForm({
    ...values,
    // Prompts are not persisted in recipes, so they must never block saving
    // an otherwise reusable settings snapshot.
    prompt: "recipe settings",
    // Edit inputs are transient uploads, never stored in recipes either.
    ...(values.editMode
      ? {
          editSource: values.editSource || "recipe-source",
          ...(maskRole(referenceMode(backend, values.editMode)) && !values.editMask
            ? { editMask: "recipe-mask" }
            : {}),
        }
      : {}),
  }, locale, { backend, limits, redrawBackend, promptStyles });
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
  const selectedStyle = promptStyles?.find(
    (item) => item.id === offeredPromptStyle(values.promptStyle, promptStyles),
  );
  if (
    Number(values.negativeGuidanceStrength) > 0 &&
    !values.negativePrompt.trim() &&
    !selectedStyle?.negative_append?.trim()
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
        acceleration_mode: values.accelerationMode,
        ...(params.workflow ? { workflow: params.workflow } : {}),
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
        ...(params.magic_prompt !== undefined
          ? { magic_prompt: params.magic_prompt }
          : {}),
        ...(params.snapback !== undefined
          ? { snapback: params.snapback }
          : {}),
        negative_prompt: values.negativePrompt.trim(),
        negative_guidance_strength:
          params.negative_guidance_strength ??
          Number(values.negativeGuidanceStrength),
        negative_guidance_steps:
          params.negative_guidance_steps ??
          Number(values.negativeGuidanceSteps),
        ...(params.prompt_adherence_strength !== undefined
          ? { prompt_adherence_strength: params.prompt_adherence_strength }
          : {}),
        cfg: params.cfg ?? Number(values.cfg),
        sampler: values.sampler as Sampler,
        scheduler: values.scheduler as Scheduler,
        final_cleanup: values.finalCleanup,
        final_cleanup_strength: Number(values.finalCleanupStrength),
        restoration_mode: values.restorationMode,
        restoration_strength: Number(values.restorationStrength),
        tonal_balance: values.tonalBalance,
        prompt_style: offeredPromptStyle(values.promptStyle, promptStyles),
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
