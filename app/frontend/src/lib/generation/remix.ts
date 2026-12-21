import type {
  GenerationData,
  Job,
  JobSubmission,
  JobSubmitParams,
  IdentityReference,
  LoraSelection,
  OutputFormat,
  RestorationMode,
  VisualRelayMode,
  Sampler,
  Scheduler,
  MossWorkflow,
} from "../../types/api";
import {
  MAX_DIMENSION,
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
  SAMPLERS,
  SCHEDULERS,
  VISUAL_RELAY_MODES,
} from "./capabilities";
import {
  INITIAL_GENERATION_FORM,
  generationFormFromEnhancement,
  type GenerationFormValues,
  type GenerationRemix,
} from "./form";
import { validateLoras } from "./validation";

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

export function compatibleVisualRelayMode(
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

export function compatibleModel(value: unknown, maxParts = 2): string | null {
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
  // Recorded values are restored verbatim; the composer re-applies the
  // selected model's published presets once the model list is loaded.
  const steps = compatibleInteger(base?.steps, 1, MAX_STEPS);
  if (steps !== null) {
    values.steps = String(steps);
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
  if (decodeVae !== null) {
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
  const steps = compatibleInteger(
    requested?.steps ?? effective?.steps,
    1,
    MAX_STEPS,
  );
  if (steps !== null) {
    values.steps = String(steps);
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
  if (decodeVae !== null) {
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
