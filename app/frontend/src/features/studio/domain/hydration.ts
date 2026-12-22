import {
  clampSteps,
  compatibleDecodeVae,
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
    accelerationMode: params.acceleration_mode ?? "standard",
    workflow: params.workflow ?? "standard",
    width: String(params.width),
    height: String(params.height),
    seed: String(params.seed),
    steps: String(clampSteps(params.steps, backend, params.workflow)),
    model: params.model,
    decodeVae: compatibleDecodeVae(backend, params.decode_vae || current.decodeVae),
    vaeDegrid: params.vae_degrid ?? true,
    magicPrompt: params.magic_prompt ?? false,
    negativePrompt: params.negative_prompt,
    cfg: String(params.cfg),
    sampler: params.sampler,
    scheduler: params.scheduler,
    negativeGuidanceStrength: String(params.negative_guidance_strength),
    negativeGuidanceSteps: String(params.negative_guidance_steps),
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
    accelerationMode: params.acceleration_mode ?? "standard",
    workflow: params.workflow ?? "standard",
    width: String(params.width),
    height: String(params.height),
    steps: String(clampSteps(params.steps, backend, params.workflow)),
    seed: String(params.seed),
    model: params.model,
    decodeVae: compatibleDecodeVae(backend, params.decode_vae || (defaultDecodeVae ?? current.decodeVae)),
    vaeDegrid: params.vae_degrid ?? true,
    magicPrompt: params.magic_prompt ?? false,
    negativePrompt: params.negative_prompt,
    cfg: String(params.cfg),
    sampler: params.sampler,
    scheduler: params.scheduler,
    negativeGuidanceStrength: String(params.negative_guidance_strength),
    negativeGuidanceSteps: String(params.negative_guidance_steps),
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
