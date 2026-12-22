import type {
  EnhancementSettings,
  JobSubmission,
  LoraSelection,
  OutputFormat,
  VisualRelayMode,
  Sampler,
  Scheduler,
  ModelBackend,
} from "../../types/api";
import type { Locale } from "../../i18n";
import {
  MAX_DIMENSION,
  MAX_LORAS,
  MAX_LORA_STRENGTH,
  MAX_PIXELS,
  MAX_PROMPT_LENGTH,
  MAX_STEPS,
  MAX_STRUCTURE_CONTROL_STRENGTH,
  MAX_UINT64,
  MAX_VISUAL_RELAY_PIXELS,
  MAX_VISUAL_RELAY_PREFIX_LENGTH,
  MIN_STRUCTURE_CONTROL_STRENGTH,
  OUTPUT_FORMATS,
  RESTORATION_MODES,
  composerWorkflow,
  isFixedProtocol,
} from "./capabilities";
import {
  expectedOutputSize,
  type GenerationErrors,
  type GenerationField,
  type GenerationFormValues,
  type GenerationSettingsValidation,
  type GenerationValidation,
  type GenerationValidationContext,
} from "./form";
import { compatibleModel, compatibleVisualRelayMode } from "./remix";
import { localizeGenerationErrors } from "./errors";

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

export function validateLoras(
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

export function validateGenerationForm(
  values: GenerationFormValues,
  locale: Locale = "en-US",
  context: GenerationValidationContext = {},
): GenerationValidation {
  // Every family rule below reads descriptor fields; ``backend`` is the
  // service's description, or a name-based stand-in before it loads.
  const backend = context.backend;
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
  const policy = backend?.composer;
  const workflowOption = composerWorkflow(backend, values.workflow ?? values.mossWorkflow);
  const acceptsMossWorkflow = policy?.workflow_param === "moss_workflow";
  if (policy?.workflow_param === "workflow" && values.workflow) params.workflow = values.workflow;
  else if (acceptsMossWorkflow) params.moss_workflow = values.mossWorkflow;
  if (values.mossWorkflow === "fast" && !acceptsMossWorkflow) {
    errors.mossWorkflow = "MOSS Fast requires a MOSS SFT model.";
  }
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
      // Ranges are published per model; without a description only the
      // global bound applies and the service validates the rest.
      const minimumSteps = fixedWorkflowSteps ?? (policy ? policy.fixed_steps ?? (values.performanceMode === "fast" ? 4 : policy.steps_min) :
        backend?.fixed_steps ?? 1);
      const maximumSteps = fixedWorkflowSteps ?? (policy ? policy.fixed_steps ?? policy.steps_max :
        backend?.fixed_steps ?? MAX_STEPS);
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
    if (backend && !backend.backend_params.includes("decode_vae")) {
      errors.decodeVae = `${backend.display_name} does not support a separate decode VAE.`;
    } else if (
      decodeVae.length > 255 ||
      decodeVae === "." ||
      decodeVae === ".." ||
      decodeVae.includes("/") ||
      decodeVae.includes("\\")
    ) {
      errors.decodeVae = "Use a checkpoint ID or filename, not a path.";
    } else if (
      // The service lists the decode VAEs compatible with this model.
      backend?.decode_vaes &&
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
  if (backend && isFixedProtocol(backend)) {
    const fixedSteps = backend.composer?.fixed_steps ?? backend.fixed_steps;
    const protocol = `${backend.display_name} requires ${fixedSteps} steps and CFG 1, without negative prompts.`;
    if (Number(values.steps) !== fixedSteps) errors.steps = protocol;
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
  if (backend) {
    const b = backend;
    const unsupported = `${b.display_name} does not support this feature.`;
    // A fixed workflow pins its own sampler and scheduler.
    const samplers = workflowOption?.fixed_steps && workflowOption.sampler ? [workflowOption.sampler] : b.samplers;
    const schedulers = workflowOption?.fixed_steps && workflowOption.scheduler ? [workflowOption.scheduler] : b.schedulers;
    if (values.performanceMode !== "standard" && !b.capabilities.includes("denoise.fast-4")) {
      errors.performanceMode = unsupported;
    }
    if (values.variationMode !== "stable" && !b.capabilities.includes("denoise.explore-8")) {
      errors.variationMode = unsupported;
    }
    if (samplers.length > 0 && !samplers.includes(values.sampler)) {
      errors.sampler = unsupported;
    }
    if (schedulers.length > 0 && !schedulers.includes(values.scheduler)) {
      errors.scheduler = unsupported;
    }
    if (!b.guidance_modes.includes("cfg") && Number(values.cfg) !== 1) {
      errors.cfg ??= `${b.display_name} requires CFG 1.`;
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
    // Edit inputs are transient uploads, never stored in recipes either.
    ...(values.editMode
      ? {
          editSource: values.editSource || "recipe-source",
          ...(values.editMode === "inpaint" && !values.editMask
            ? { editMask: "recipe-mask" }
            : {}),
        }
      : {}),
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
        ...(params.magic_prompt !== undefined
          ? { magic_prompt: params.magic_prompt }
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
