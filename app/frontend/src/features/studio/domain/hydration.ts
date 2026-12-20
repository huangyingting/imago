import {
  clampSteps,
  isMossModel,
  generationFormFromEnhancement,
  type GenerationFormValues,
} from "../../../lib/generation";
import type {
  ComposerOptions,
  GenerationDefaults,
  ModelBackend,
  Recipe,
  VisualRelayMode,
  VisualRelayPresetOption,
} from "../../../types/api";

function normalizeVisualRelayMode(value: unknown): VisualRelayMode {
  return value === "fast" || value === "fidelity" ? value : "off";
}

export function matchingVisualRelayPreset(
  prefix: string,
  presets: VisualRelayPresetOption[] | undefined,
): string {
  return presets?.find((preset) => preset.prefix === prefix.trim())?.id ??
    "custom";
}

export function restoreVisualRelayPresetSelections(
  values: Partial<GenerationFormValues>,
  presets: ComposerOptions["visual_relay_presets"],
): Partial<GenerationFormValues> {
  const restored = { ...values };
  if (typeof values.visualRelaySourcePrefix === "string") {
    restored.visualRelaySourcePreset = matchingVisualRelayPreset(
      values.visualRelaySourcePrefix,
      presets?.source,
    );
  }
  if (typeof values.visualRelayTargetPrefix === "string") {
    restored.visualRelayTargetPreset = matchingVisualRelayPreset(
      values.visualRelayTargetPrefix,
      presets?.target,
    );
  }
  return restored;
}

function resolveHydratedDecodeVae(
  params: { model: string; scheduler?: string; moss_workflow?: string; decode_vae?: string },
  backend: ModelBackend | undefined,
  fallback: string | undefined,
): string {
  if (backend && !backend.backend_params.includes("decode_vae")) {
    return "";
  }
  const allowed = backend?.decode_vaes ?? [];
  if (params.decode_vae) {
    if (allowed.length > 0 && !allowed.includes(params.decode_vae)) {
      return "";
    }
    return params.decode_vae;
  }
  if (!fallback) return "";
  if (allowed.length > 0) {
    return allowed.includes(fallback) ? fallback : "";
  }
  if (
    isMossModel(params.model) ||
    params.scheduler === "moss" ||
    params.moss_workflow === "two-pass" ||
    params.moss_workflow === "fast"
  ) {
    return fallback.toLowerCase().includes("flux2") ? fallback : "";
  }
  return fallback;
}

export function formFromDefaults(
  current: GenerationFormValues,
  defaults: GenerationDefaults,
): GenerationFormValues {
  const params = defaults.params;
  const backend = defaults.options.model_backends?.[params.model];
  const sourcePrefix =
    params.visual_relay_source_prefix ?? current.visualRelaySourcePrefix;
  const targetPrefix =
    params.visual_relay_target_prefix ?? current.visualRelayTargetPrefix;
  return {
    ...current,
    prompt: defaults.prompt,
    performanceMode: params.performance_mode ?? "standard",
    accelerationMode: params.acceleration_mode ?? "standard",
    variationMode: params.variation_mode ?? "stable",
    mossWorkflow: params.moss_workflow ?? "standard",
    workflow: params.workflow && params.workflow !== "standard" ? params.workflow : undefined,
    width: String(params.width),
    height: String(params.height),
    seed: String(params.seed),
    steps: String(
      params.performance_mode === "fast" ? 4 : clampSteps(
        params.steps, params.model,
        defaults.options.model_backends?.[params.model], params.scheduler,
        params.moss_workflow,
      ),
    ),
    model: params.model,
    decodeVae: resolveHydratedDecodeVae(params, backend, current.decodeVae),
    vaeDegrid: params.vae_degrid ?? true,
    negativePrompt: params.negative_prompt,
    cfg: String(params.cfg),
    sampler: params.sampler,
    scheduler: params.scheduler,
    negativeGuidanceStrength: String(params.negative_guidance_strength),
    negativeGuidanceSteps: String(params.negative_guidance_steps),
    anatomyReview: params.anatomy_review,
    finalCleanup: params.final_cleanup ?? false,
    finalCleanupStrength: String(params.final_cleanup_strength ?? 0.4),
    restorationMode: params.restoration_mode ?? "off",
    restorationStrength: String(params.restoration_strength ?? 1),
    tonalBalance: params.tonal_balance ?? false,
    promptStyle: params.prompt_style ?? "off",
    promptPrefix: params.prompt_prefix ?? "",
    visualRelayMode: normalizeVisualRelayMode(params.visual_relay_mode),
    visualRelaySourcePreset: matchingVisualRelayPreset(
      sourcePrefix,
      defaults.options.visual_relay_presets?.source,
    ),
    visualRelaySourcePrefix: sourcePrefix,
    visualRelayTargetPreset: matchingVisualRelayPreset(
      targetPrefix,
      defaults.options.visual_relay_presets?.target,
    ),
    visualRelayTargetPrefix: targetPrefix,
    ...(defaults.options.structure_control
      ? {
          structureControlType:
            defaults.options.structure_control.default_type,
          structureControlMode:
            defaults.options.structure_control.default_mode ?? "fast",
          structureControlStrength: String(
            defaults.options.structure_control.default_strength,
          ),
        }
      : {}),
    outputSubdir: defaults.output.subdir,
    outputFormat: defaults.output.format,
    loras: structuredClone(params.loras),
    ...(defaults.enhancement
      ? generationFormFromEnhancement(defaults.enhancement)
      : {}),
  };
}

export function formFromRecipe(
  current: GenerationFormValues,
  recipe: Recipe,
  presets?: ComposerOptions["visual_relay_presets"],
  defaultDecodeVae?: string,
  backend?: ModelBackend,
): GenerationFormValues {
  const params = recipe.params;
  const sourcePrefix =
    params.visual_relay_source_prefix ?? current.visualRelaySourcePrefix;
  const targetPrefix =
    params.visual_relay_target_prefix ?? current.visualRelayTargetPrefix;
  return {
    ...current,
    performanceMode: params.performance_mode ?? "standard",
    accelerationMode: params.acceleration_mode ?? "standard",
    variationMode: params.variation_mode ?? "stable",
    mossWorkflow: params.moss_workflow ?? "standard",
    workflow: params.workflow && params.workflow !== "standard" ? params.workflow : undefined,
    width: String(params.width),
    height: String(params.height),
    steps: String(
      params.performance_mode === "fast" ? 4 : clampSteps(params.steps, params.model, backend, params.scheduler, params.moss_workflow),
    ),
    seed: String(params.seed),
    model: params.model,
    decodeVae: resolveHydratedDecodeVae(params, backend, defaultDecodeVae ?? current.decodeVae),
    vaeDegrid: params.vae_degrid ?? true,
    negativePrompt: params.negative_prompt,
    cfg: String(params.cfg),
    sampler: params.sampler,
    scheduler: params.scheduler,
    negativeGuidanceStrength: String(params.negative_guidance_strength),
    negativeGuidanceSteps: String(params.negative_guidance_steps),
    anatomyReview: params.anatomy_review,
    finalCleanup: params.final_cleanup ?? false,
    finalCleanupStrength: String(params.final_cleanup_strength ?? 0.4),
    restorationMode: params.restoration_mode ?? "off",
    restorationStrength: String(params.restoration_strength ?? 1),
    tonalBalance: params.tonal_balance ?? false,
    promptStyle: params.prompt_style ?? "off",
    promptPrefix: params.prompt_prefix ?? "",
    visualRelayMode: normalizeVisualRelayMode(params.visual_relay_mode),
    visualRelaySourcePreset: matchingVisualRelayPreset(
      sourcePrefix,
      presets?.source,
    ),
    visualRelaySourcePrefix: sourcePrefix,
    visualRelayTargetPreset: matchingVisualRelayPreset(
      targetPrefix,
      presets?.target,
    ),
    visualRelayTargetPrefix: targetPrefix,
    outputSubdir: recipe.output.subdir,
    outputFormat: recipe.output.format ?? current.outputFormat,
    loras: structuredClone(params.loras),
    ...(recipe.enhancement
      ? generationFormFromEnhancement(recipe.enhancement)
      : {}),
  };
}
