import {
  generationFormFromEnhancement,
  isMossModel,
  type GenerationFormValues,
} from "../../../lib/generation";
import type {
  EnhancementSettings,
  JobSubmission,
  RecipeSettings,
} from "../../../types/api";

export const STUDIO_GENERATION_SPEC_VERSION = 2 as const;

export interface StudioGenerationSpec {
  version: typeof STUDIO_GENERATION_SPEC_VERSION;
  prompt: {
    positive: string;
    negative: string;
    style?: string;
    prefix?: string;
  };
  canvas: {
    width: string;
    height: string;
  };
  mode: {
    performance: GenerationFormValues["performanceMode"];
    acceleration?: GenerationFormValues["accelerationMode"];
    variation: GenerationFormValues["variationMode"];
    kind: GenerationFormValues["visualRelayMode"];
    visualRelay: {
      source: { selectorId: string; prefix: string };
      target: { selectorId: string; prefix: string };
    };
  };
  render: {
    model: string;
    mossWorkflow?: GenerationFormValues["mossWorkflow"];
    workflow?: string;
    decodeVae?: string;
    vaeDegrid?: boolean;
    seed: string;
    sampling: {
      steps: string;
      cfg: string;
      sampler: GenerationFormValues["sampler"];
      scheduler: GenerationFormValues["scheduler"];
    };
  };
  edit?: {
    mode?: string;
    source?: string;
    references?: string[];
    mask?: string;
    strength?: string;
    resolution?: string;
    useSourceSize?: boolean;
  };
  conditioning: {
    negativeGuidance: {
      strength: string;
      steps: string;
    };
    adapters: GenerationFormValues["loras"];
  };
  quality: {
    anatomyReview: boolean;
  };
  postprocess: {
    preset: {
      id: string;
      revision: string;
    };
    finalCleanup: {
      enabled: boolean;
      strength: string;
    };
    restoration: {
      mode: GenerationFormValues["restorationMode"];
      strength: string;
    };
    tonalBalance: boolean;
    modelUpscale: {
      enabled: boolean;
      model: string;
      resolution: string;
    };
    dlss5: {
      enabled: boolean;
      position: string;
      intensity: string;
      style: string;
      tone: string;
      structure: string;
      skin: string;
      autoMask: boolean;
      seed: string;
    };
    tiledRedraw: {
      enabled: boolean;
      model?: string;
      loras?: GenerationFormValues["loras"];
      upscaleModel: string;
      upscaleBy: string;
      steps: string;
      sampler: string;
      scheduler: string;
      denoise: string;
      traversal: string;
      seed: string;
    };
    colorMatch: {
      enabled: boolean;
      method: string;
      strength: string;
    };
    seedvr2: {
      enabled: boolean;
      model: string;
      resolution: string;
      maxResolution: string;
      colorCorrection: string;
      seed: string;
      degrid: boolean;
    };
    blend: {
      enabled: boolean;
      upscaleModel: string;
      refinerModel: string;
      factor: string;
      mode: string;
    };
  };
  output: {
    subdir: string;
    format: GenerationFormValues["outputFormat"];
  };
}

export function generationSpecFromForm(
  values: GenerationFormValues,
): StudioGenerationSpec {
  return {
    version: STUDIO_GENERATION_SPEC_VERSION,
    prompt: {
      positive: values.prompt,
      negative: values.negativePrompt,
      style: values.promptStyle || "off",
      prefix: values.promptPrefix,
    },
    canvas: {
      width: values.width,
      height: values.height,
    },
    mode: {
      performance: values.performanceMode,
      acceleration: values.accelerationMode,
      variation: values.variationMode,
      kind: values.visualRelayMode,
      visualRelay: {
        source: {
          selectorId: values.visualRelaySourcePreset,
          prefix: values.visualRelaySourcePrefix,
        },
        target: {
          selectorId: values.visualRelayTargetPreset,
          prefix: values.visualRelayTargetPrefix,
        },
      },
    },
    render: {
      model: values.model,
      mossWorkflow: values.mossWorkflow,
      workflow: values.workflow,
      decodeVae: values.decodeVae,
      vaeDegrid: values.vaeDegrid,
      seed: values.seed,
      sampling: {
        steps: values.steps,
        cfg: values.cfg,
        sampler: values.sampler,
        scheduler: values.scheduler,
      },
    },
    ...(values.editMode ? {
      edit: {
        mode: values.editMode,
        source: values.editSource,
        references: values.editReferences ? [...values.editReferences] : undefined,
        mask: values.editMask,
        strength: values.editStrength,
        resolution: values.editResolution,
        useSourceSize: values.editUseSourceSize,
      },
    } : {}),
    conditioning: {
      negativeGuidance: {
        strength: values.negativeGuidanceStrength,
        steps: values.negativeGuidanceSteps,
      },
      adapters: structuredClone(values.loras),
    },
    quality: {
      anatomyReview: values.anatomyReview,
    },
    postprocess: {
      preset: {
        id: values.enhancementPreset,
        revision: values.enhancementRevision,
      },
      finalCleanup: {
        enabled: values.finalCleanup,
        strength: values.finalCleanupStrength,
      },
      restoration: {
        mode: values.restorationMode,
        strength: values.restorationStrength,
      },
      tonalBalance: values.tonalBalance,
      modelUpscale: {
        enabled: values.modelUpscaleEnabled,
        model: values.modelUpscaleModel,
        resolution: values.modelUpscaleResolution,
      },
      dlss5: {
        enabled: values.dlss5Enabled,
        position: values.dlss5Position,
        intensity: values.dlss5Intensity,
        style: values.dlss5Style,
        tone: values.dlss5Tone,
        structure: values.dlss5Structure,
        skin: values.dlss5Skin,
        autoMask: values.dlss5AutoMask,
        seed: values.dlss5Seed,
      },
      tiledRedraw: {
        enabled: values.tiledRedrawEnabled,
        model: values.tiledRedrawModel,
        loras: structuredClone(values.tiledRedrawLoras),
        upscaleModel: values.tiledRedrawUpscaleModel,
        upscaleBy: values.tiledRedrawUpscaleBy,
        steps: values.tiledRedrawSteps,
        sampler: values.tiledRedrawSampler,
        scheduler: values.tiledRedrawScheduler,
        denoise: values.tiledRedrawDenoise,
        traversal: values.tiledRedrawTraversal,
        seed: values.tiledRedrawSeed,
      },
      colorMatch: {
        enabled: values.colorMatchEnabled,
        method: values.colorMatchMethod,
        strength: values.colorMatchStrength,
      },
      seedvr2: {
        enabled: values.seedvr2Enabled,
        model: values.seedvr2Model,
        resolution: values.seedvr2Resolution,
        maxResolution: values.seedvr2MaxResolution,
        colorCorrection: values.seedvr2ColorCorrection,
        seed: values.seedvr2Seed,
        degrid: values.seedvr2Degrid,
      },
      blend: {
        enabled: values.blendEnabled,
        upscaleModel: values.blendUpscaleModel,
        refinerModel: values.blendRefinerModel,
        factor: values.blendFactor,
        mode: values.blendMode,
      },
    },
    output: {
      subdir: values.outputSubdir,
      format: values.outputFormat,
    },
  };
}

export function generationFormFromSpec(
  spec: StudioGenerationSpec,
): GenerationFormValues {
  return {
    prompt: spec.prompt.positive,
    negativePrompt: spec.prompt.negative,
    promptStyle: spec.prompt.style ?? "off",
    promptPrefix: spec.prompt.prefix ?? "",
    width: spec.canvas.width,
    height: spec.canvas.height,
    model: spec.render.model,
    mossWorkflow: spec.render.mossWorkflow ?? "standard",
    workflow: spec.render.workflow,
    editMode: spec.edit?.mode,
    editSource: spec.edit?.source,
    editReferences: spec.edit?.references ? [...spec.edit.references] : undefined,
    editMask: spec.edit?.mask,
    editStrength: spec.edit?.strength,
    editResolution: spec.edit?.resolution,
    editUseSourceSize: spec.edit?.useSourceSize,
    decodeVae: spec.render.decodeVae ?? "",
    vaeDegrid: spec.render.vaeDegrid ?? true,
    seed: spec.render.seed,
    performanceMode: spec.mode.performance,
    accelerationMode: spec.mode.acceleration ?? "standard",
    variationMode: spec.mode.variation,
    visualRelayMode: spec.mode.kind,
    visualRelaySourcePreset: spec.mode.visualRelay.source.selectorId,
    visualRelaySourcePrefix: spec.mode.visualRelay.source.prefix,
    visualRelayTargetPreset: spec.mode.visualRelay.target.selectorId,
    visualRelayTargetPrefix: spec.mode.visualRelay.target.prefix,
    structureControlType: "depth",
    structureControlMode: "fast",
    structureControlStrength: "1",
    steps: spec.render.sampling.steps,
    cfg: spec.render.sampling.cfg,
    sampler: spec.render.sampling.sampler,
    scheduler: spec.render.sampling.scheduler,
    negativeGuidanceStrength:
      spec.conditioning.negativeGuidance.strength,
    negativeGuidanceSteps: spec.conditioning.negativeGuidance.steps,
    loras: structuredClone(spec.conditioning.adapters),
    anatomyReview: spec.quality.anatomyReview,
    finalCleanup: spec.postprocess.finalCleanup.enabled,
    finalCleanupStrength: spec.postprocess.finalCleanup.strength,
    restorationMode: spec.postprocess.restoration.mode,
    restorationStrength: spec.postprocess.restoration.strength,
    tonalBalance: spec.postprocess.tonalBalance,
    modelUpscaleEnabled: spec.postprocess.modelUpscale.enabled,
    modelUpscaleModel: spec.postprocess.modelUpscale.model,
    modelUpscaleResolution: spec.postprocess.modelUpscale.resolution,
    dlss5Enabled: spec.postprocess.dlss5.enabled,
    dlss5Position: spec.postprocess.dlss5.position,
    dlss5Intensity: spec.postprocess.dlss5.intensity,
    dlss5Style: spec.postprocess.dlss5.style,
    dlss5Tone: spec.postprocess.dlss5.tone,
    dlss5Structure: spec.postprocess.dlss5.structure,
    dlss5Skin: spec.postprocess.dlss5.skin,
    dlss5AutoMask: spec.postprocess.dlss5.autoMask,
    dlss5Seed: spec.postprocess.dlss5.seed,
    enhancementPreset: spec.postprocess.preset.id,
    enhancementRevision: spec.postprocess.preset.revision,
    tiledRedrawEnabled: spec.postprocess.tiledRedraw.enabled,
    tiledRedrawModel: spec.postprocess.tiledRedraw.model ?? "",
    tiledRedrawLoras: structuredClone(spec.postprocess.tiledRedraw.loras ?? []),
    tiledRedrawUpscaleModel: spec.postprocess.tiledRedraw.upscaleModel,
    tiledRedrawUpscaleBy: spec.postprocess.tiledRedraw.upscaleBy,
    tiledRedrawSteps: spec.postprocess.tiledRedraw.steps,
    tiledRedrawSampler: spec.postprocess.tiledRedraw.sampler,
    tiledRedrawScheduler: spec.postprocess.tiledRedraw.scheduler,
    tiledRedrawDenoise: spec.postprocess.tiledRedraw.denoise,
    tiledRedrawTraversal: spec.postprocess.tiledRedraw.traversal,
    tiledRedrawSeed: spec.postprocess.tiledRedraw.seed,
    colorMatchEnabled: spec.postprocess.colorMatch.enabled,
    colorMatchMethod: spec.postprocess.colorMatch.method,
    colorMatchStrength: spec.postprocess.colorMatch.strength,
    seedvr2Enabled: spec.postprocess.seedvr2.enabled,
    seedvr2Model: spec.postprocess.seedvr2.model,
    seedvr2Resolution: spec.postprocess.seedvr2.resolution,
    seedvr2MaxResolution: spec.postprocess.seedvr2.maxResolution,
    seedvr2ColorCorrection: spec.postprocess.seedvr2.colorCorrection,
    seedvr2Seed: spec.postprocess.seedvr2.seed,
    seedvr2Degrid: spec.postprocess.seedvr2.degrid,
    blendEnabled: spec.postprocess.blend.enabled,
    blendUpscaleModel: spec.postprocess.blend.upscaleModel,
    blendRefinerModel: spec.postprocess.blend.refinerModel,
    blendFactor: spec.postprocess.blend.factor,
    blendMode: spec.postprocess.blend.mode,
    outputSubdir: spec.output.subdir,
    outputFormat: spec.output.format,
  };
}

function enhancementFromSpec(
  spec: StudioGenerationSpec,
): EnhancementSettings {
  const postprocess = spec.postprocess;
  return {
    preset: postprocess.preset.id || "custom",
    model_upscale: {
      enabled: postprocess.modelUpscale.enabled,
      model: postprocess.modelUpscale.model,
      resolution: Number(postprocess.modelUpscale.resolution),
    },
    dlss5: {
      enabled: postprocess.dlss5.enabled,
      position: postprocess.dlss5.position,
      intensity: Number(postprocess.dlss5.intensity),
      style: Number(postprocess.dlss5.style),
      tone: Number(postprocess.dlss5.tone),
      structure: Number(postprocess.dlss5.structure),
      skin: Number(postprocess.dlss5.skin),
      auto_mask: postprocess.dlss5.autoMask,
      seed: postprocess.dlss5.seed.trim().toLowerCase() === "generation"
        ? "generation"
        : Number(postprocess.dlss5.seed),
    },
    ...(postprocess.preset.id !== "custom" && postprocess.preset.revision
      ? { revision: Number(postprocess.preset.revision) }
      : {}),
    tiled_redraw: {
      enabled: postprocess.tiledRedraw.enabled,
      ...(postprocess.tiledRedraw.model ? { model: postprocess.tiledRedraw.model } : {}),
      ...(postprocess.tiledRedraw.loras && postprocess.tiledRedraw.loras.length > 0
        ? { loras: structuredClone(postprocess.tiledRedraw.loras) }
        : {}),
      upscale_model: postprocess.tiledRedraw.upscaleModel,
      upscale_by: Number(postprocess.tiledRedraw.upscaleBy),
      steps: Number(postprocess.tiledRedraw.steps),
      sampler: postprocess.tiledRedraw.sampler,
      scheduler: postprocess.tiledRedraw.scheduler,
      denoise: Number(postprocess.tiledRedraw.denoise),
      traversal: postprocess.tiledRedraw.traversal,
      seed: postprocess.tiledRedraw.seed,
    },
    color_match: {
      enabled: postprocess.colorMatch.enabled,
      method: postprocess.colorMatch.method,
      strength: Number(postprocess.colorMatch.strength),
    },
    seedvr2: {
      enabled: postprocess.seedvr2.enabled,
      model: postprocess.seedvr2.model,
      resolution: Number(postprocess.seedvr2.resolution),
      max_resolution: Number(postprocess.seedvr2.maxResolution),
      color_correction: postprocess.seedvr2.colorCorrection,
      seed: Number(postprocess.seedvr2.seed),
      degrid: postprocess.seedvr2.degrid,
    },
    blend: {
      enabled: postprocess.blend.enabled,
      upscale_model: postprocess.blend.upscaleModel,
      refiner_model: postprocess.blend.refinerModel || null,
      factor: Number(postprocess.blend.factor),
      mode: postprocess.blend.mode,
    },
  };
}

function jobEditFromSpec(
  mode: string,
  source: string,
  edit: NonNullable<StudioGenerationSpec["edit"]>,
): NonNullable<JobSubmission["edit"]> {
  const references = (edit.references ?? []).filter(Boolean);
  const resolution = edit.resolution?.trim() ? Number(edit.resolution) : undefined;
  return {
    mode,
    source,
    ...(references.length > 0 && mode !== "remove_background" ? { references } : {}),
    ...(edit.mask ? { mask: edit.mask } : {}),
    ...(edit.strength ? { strength: Number(edit.strength) } : {}),
    ...(resolution !== undefined && Number.isFinite(resolution) ? { resolution } : {}),
    ...(edit.useSourceSize ? { use_source_size: true } : {}),
  };
}

export function jobSubmissionFromGenerationSpec(
  spec: StudioGenerationSpec,
): JobSubmission {
  const relay = spec.mode.visualRelay;
  const seed = spec.render.seed.trim();
  return {
    prompt: spec.prompt.positive.trim(),
    params: {
      seed: seed.toLowerCase() === "random"
        ? "random"
        : BigInt(seed),
      performance_mode: spec.mode.performance,
      acceleration_mode: spec.mode.acceleration ?? "standard",
      variation_mode: spec.mode.variation,
      ...(spec.render.mossWorkflow === "two-pass" || spec.render.mossWorkflow === "fast" || spec.render.sampling.scheduler === "moss" || isMossModel(spec.render.model)
        ? { moss_workflow: spec.render.mossWorkflow ?? "standard" } : {}),
      ...(spec.render.workflow && spec.render.workflow !== "standard" ? { workflow: spec.render.workflow } : {}),
      width: Number(spec.canvas.width),
      height: Number(spec.canvas.height),
      steps: Number(spec.render.sampling.steps),
      model: spec.render.model.trim(),
      ...(spec.render.decodeVae?.trim()
        ? { decode_vae: spec.render.decodeVae.trim() }
        : {}),
      ...(!isMossModel(spec.render.model) && spec.render.vaeDegrid !== undefined
        ? { vae_degrid: spec.render.vaeDegrid }
        : {}),
      negative_prompt: spec.prompt.negative.trim(),
      negative_guidance_strength:
        Number(spec.conditioning.negativeGuidance.strength),
      negative_guidance_steps:
        Number(spec.conditioning.negativeGuidance.steps),
      cfg: Number(spec.render.sampling.cfg),
      sampler: spec.render.sampling.sampler || undefined,
      scheduler: spec.render.sampling.scheduler || undefined,
      anatomy_review: spec.quality.anatomyReview,
      final_cleanup: spec.postprocess.finalCleanup.enabled,
      final_cleanup_strength: Number(spec.postprocess.finalCleanup.strength),
      restoration_mode: spec.postprocess.restoration.mode,
      restoration_strength: Number(spec.postprocess.restoration.strength),
      tonal_balance: spec.postprocess.tonalBalance,
      prompt_style: spec.prompt.style ?? "off",
      ...(spec.prompt.style === "custom"
        ? { prompt_prefix: (spec.prompt.prefix ?? "").trim() }
        : {}),
      visual_relay_mode: spec.mode.kind,
      ...(spec.mode.kind === "off"
        ? {}
        : {
            visual_relay_source_prefix: relay.source.prefix.trim(),
            visual_relay_target_prefix: relay.target.prefix.trim(),
          }),
      loras: structuredClone(spec.conditioning.adapters),
    },
    ...(spec.edit?.mode && spec.edit.source ? { edit: jobEditFromSpec(spec.edit.mode, spec.edit.source, spec.edit) } : {}),
    enhancement: enhancementFromSpec(spec),
    output: {
      subdir: spec.output.subdir.trim(),
      format: spec.output.format,
    },
  };
}

export function recipeSettingsFromGenerationSpec(
  spec: StudioGenerationSpec,
): RecipeSettings {
  const submission = jobSubmissionFromGenerationSpec(spec);
  return {
    params: {
      ...submission.params!,
      seed: submission.params?.seed ?? "random",
      width: submission.params?.width ?? Number(spec.canvas.width),
      height: submission.params?.height ?? Number(spec.canvas.height),
      steps:
        submission.params?.steps ?? Number(spec.render.sampling.steps),
      model: submission.params?.model ?? spec.render.model,
      ...(submission.params?.decode_vae
        ? { decode_vae: submission.params.decode_vae }
        : {}),
      negative_prompt:
        submission.params?.negative_prompt ?? spec.prompt.negative,
      negative_guidance_strength:
        submission.params?.negative_guidance_strength ??
        Number(spec.conditioning.negativeGuidance.strength),
      negative_guidance_steps:
        submission.params?.negative_guidance_steps ??
        Number(spec.conditioning.negativeGuidance.steps),
      cfg: submission.params?.cfg ?? Number(spec.render.sampling.cfg),
      sampler:
        spec.render.sampling.sampler as RecipeSettings["params"]["sampler"],
      scheduler:
        spec.render.sampling.scheduler as RecipeSettings["params"]["scheduler"],
      anatomy_review: spec.quality.anatomyReview,
      final_cleanup: spec.postprocess.finalCleanup.enabled,
      final_cleanup_strength: Number(spec.postprocess.finalCleanup.strength),
      restoration_mode: spec.postprocess.restoration.mode,
      restoration_strength: Number(spec.postprocess.restoration.strength),
      tonal_balance: spec.postprocess.tonalBalance,
      prompt_style: spec.prompt.style ?? "off",
      ...(spec.prompt.style === "custom"
        ? { prompt_prefix: (spec.prompt.prefix ?? "").trim() }
        : {}),
      visual_relay_mode: spec.mode.kind,
      loras: structuredClone(spec.conditioning.adapters),
    },
    enhancement: submission.enhancement!,
    output: submission.output!,
  };
}

export function generationSpecFromJobSubmission(
  submission: JobSubmission,
  fallback: StudioGenerationSpec,
): StudioGenerationSpec {
  const values = generationFormFromSpec(fallback);
  const params = submission.params;
  values.prompt = submission.prompt;
  values.mossWorkflow = params?.moss_workflow ?? "standard";
  values.workflow = params?.workflow;
  if (submission.edit) {
    values.editMode = submission.edit.mode;
    values.editSource = submission.edit.source;
    values.editReferences = submission.edit.references ? [...submission.edit.references] : undefined;
    values.editMask = submission.edit.mask;
    values.editStrength = submission.edit.strength === undefined ? undefined : String(submission.edit.strength);
    values.editResolution = submission.edit.resolution === undefined ? undefined : String(submission.edit.resolution);
    values.editUseSourceSize = submission.edit.use_source_size;
  }
  if (params) {
    if (params.seed !== undefined) values.seed = String(params.seed);
    if (params.performance_mode !== undefined) {
      values.performanceMode = params.performance_mode;
    }
    if (params.acceleration_mode !== undefined) {
      values.accelerationMode = params.acceleration_mode;
    }
    if (params.variation_mode !== undefined) {
      values.variationMode = params.variation_mode;
    }
    if (params.width !== undefined) values.width = String(params.width);
    if (params.height !== undefined) values.height = String(params.height);
    if (params.steps !== undefined) values.steps = String(params.steps);
    if (params.model !== undefined) values.model = params.model;
    if (params.decode_vae !== undefined) {
      values.decodeVae = params.decode_vae;
    }
    if (params.vae_degrid !== undefined) {
      values.vaeDegrid = params.vae_degrid;
    }
    if (params.negative_prompt !== undefined) {
      values.negativePrompt = params.negative_prompt;
    }
    if (params.negative_guidance_strength !== undefined) {
      values.negativeGuidanceStrength =
        String(params.negative_guidance_strength);
    }
    if (params.negative_guidance_steps !== undefined) {
      values.negativeGuidanceSteps = String(params.negative_guidance_steps);
    }
    if (params.cfg !== undefined) values.cfg = String(params.cfg);
    if (params.sampler !== undefined) values.sampler = params.sampler;
    if (params.scheduler !== undefined) values.scheduler = params.scheduler;
    if (params.anatomy_review !== undefined) {
      values.anatomyReview = params.anatomy_review;
    }
    if (params.final_cleanup !== undefined) {
      values.finalCleanup = params.final_cleanup;
    }
    if (params.final_cleanup_strength !== undefined) {
      values.finalCleanupStrength = String(params.final_cleanup_strength);
    }
    if (params.restoration_mode !== undefined) {
      values.restorationMode = params.restoration_mode;
    }
    if (params.restoration_strength !== undefined) {
      values.restorationStrength = String(params.restoration_strength);
    }
    if (params.tonal_balance !== undefined) {
      values.tonalBalance = params.tonal_balance;
    }
    if (params.prompt_style !== undefined) {
      values.promptStyle = params.prompt_style;
    }
    if (params.prompt_prefix !== undefined) {
      values.promptPrefix = params.prompt_prefix;
    }
    if (params.visual_relay_mode !== undefined) {
      values.visualRelayMode = params.visual_relay_mode;
    }
    if (params.visual_relay_source_prefix !== undefined) {
      values.visualRelaySourcePreset = "custom";
      values.visualRelaySourcePrefix = params.visual_relay_source_prefix;
    }
    if (params.visual_relay_target_prefix !== undefined) {
      values.visualRelayTargetPreset = "custom";
      values.visualRelayTargetPrefix = params.visual_relay_target_prefix;
    }
    if (params.loras !== undefined) {
      values.loras = structuredClone(params.loras);
    }
  }
  if (submission.enhancement) {
    Object.assign(
      values,
      generationFormFromEnhancement(submission.enhancement),
    );
  }
  if (submission.output) {
    values.outputSubdir = submission.output.subdir;
    if (submission.output.format) {
      values.outputFormat = submission.output.format;
    }
  }
  return generationSpecFromForm(values);
}

export function generationSpecFromRecipeSettings(
  settings: RecipeSettings,
  fallback: StudioGenerationSpec,
): StudioGenerationSpec {
  const params = {
    ...settings.params,
    final_cleanup: settings.params.final_cleanup ?? false,
    final_cleanup_strength: settings.params.final_cleanup_strength ?? 0.4,
    restoration_mode: settings.params.restoration_mode ?? "off",
    restoration_strength: settings.params.restoration_strength ?? 1,
    tonal_balance: settings.params.tonal_balance ?? false,
    prompt_style: settings.params.prompt_style ?? "off",
    prompt_prefix: settings.params.prompt_prefix ?? "",
    visual_relay_mode: settings.params.visual_relay_mode ?? "off",
  };
  return generationSpecFromJobSubmission(
    {
      prompt: fallback.prompt.positive,
      params,
      enhancement: settings.enhancement,
      output: settings.output,
    },
    fallback,
  );
}

export function canonicalRecipeFingerprint(
  values: GenerationFormValues | StudioGenerationSpec,
): string {
  const spec = "version" in values ? values : generationSpecFromForm(values);
  const { edit: _edit, ...persistent } = spec;
  const workflow =
    spec.render.workflow && spec.render.workflow !== "standard"
      ? spec.render.workflow
      : undefined;
  return JSON.stringify({
    ...persistent,
    prompt: { ...spec.prompt, positive: "" },
    render: {
      ...spec.render,
      workflow,
    },
    mode: {
      ...spec.mode,
      visualRelay: {
        ...spec.mode.visualRelay,
        source: { prefix: spec.mode.visualRelay.source.prefix },
        target: { prefix: spec.mode.visualRelay.target.prefix },
      },
    },
  });
}
