import {
  clampSteps,
  compatibleDecodeVae,
  compatibleVisualRelayMode,
  generationFormFromEnhancement,
  type GenerationFormValues,
} from "../../../lib/generation";
import type {
  ComposerOptions,
  EnhancementSettings,
  GenerationDefaults,
  ModelBackend,
  Recipe,
  VisualRelayPresetOption,
} from "../../../types/api";

export function matchingVisualRelayPreset(
  prefix: string,
  presets: VisualRelayPresetOption[] | undefined,
): string {
  return presets?.find((preset) => preset.prefix === prefix.trim())?.id ??
    "custom";
}

export function restoreVisualRelayPresetSelections(
  values: Partial<GenerationFormValues>,
  presets: ComposerOptions["visual_relay_presets"] | undefined,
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

/** The form fields saved settings set: the defaults' or a recipe's params
 * and enhancement. A decode VAE the params leave out falls back to
 * ``decodeVae`` where the model lists it. */
function formFromSettings(
  current: GenerationFormValues,
  params: GenerationDefaults["params"] | Recipe["params"],
  enhancement: EnhancementSettings,
  backend: ModelBackend | undefined,
  decodeVae: string | undefined,
  /** Absent until the composer options load. */
  presets: ComposerOptions["visual_relay_presets"] | undefined,
): GenerationFormValues {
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
    seed: String(params.seed),
    steps: String(clampSteps(params.steps, backend, params.workflow)),
    model: params.model,
    decodeVae: compatibleDecodeVae(backend, params.decode_vae || decodeVae),
    // Settings leave out the toggles their model does not take; the form
    // keeps the service's value for them.
    vaeDegrid: params.vae_degrid ?? current.vaeDegrid,
    magicPrompt: params.magic_prompt ?? current.magicPrompt,
    snapback: params.snapback ?? current.snapback,
    negativePrompt: params.negative_prompt,
    cfg: String(params.cfg),
    sampler: params.sampler,
    scheduler: params.scheduler,
    negativeGuidanceStrength: String(params.negative_guidance_strength),
    negativeGuidanceSteps: String(params.negative_guidance_steps),
    promptAdherenceStrength: String(params.prompt_adherence_strength ?? 0),
    finalCleanup: params.final_cleanup,
    finalCleanupStrength: String(params.final_cleanup_strength),
    restorationMode: params.restoration_mode,
    restorationStrength: String(params.restoration_strength),
    tonalBalance: params.tonal_balance ?? false,
    promptStyle: params.prompt_style ?? "off",
    promptPrefix: params.prompt_prefix ?? "",
    visualRelayMode: compatibleVisualRelayMode(params.visual_relay_mode) ??
      "off",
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
    loras: structuredClone(params.loras),
    ...generationFormFromEnhancement(enhancement),
  };
}

export function formFromDefaults(
  current: GenerationFormValues,
  defaults: GenerationDefaults,
): GenerationFormValues {
  const { options } = defaults;
  return {
    ...formFromSettings(
      {
        ...current,
        vaeDegrid: defaults.toggles.vae_degrid,
        magicPrompt: defaults.toggles.magic_prompt,
        snapback: defaults.toggles.snapback ?? current.snapback,
      },
      defaults.params,
      defaults.enhancement,
      options.model_backends[defaults.params.model],
      current.decodeVae,
      options.visual_relay_presets,
    ),
    prompt: defaults.prompt,
    structureControlMode: options.structure_control.default_mode ?? "",
    structureControlStrength: String(options.structure_control.default_strength),
    outputSubdir: defaults.output.subdir,
    outputFormat: defaults.output.format,
  };
}

export function formFromRecipe(
  current: GenerationFormValues,
  recipe: Recipe,
  presets?: ComposerOptions["visual_relay_presets"],
  defaultDecodeVae?: string,
  backend?: ModelBackend,
): GenerationFormValues {
  return {
    ...formFromSettings(
      current,
      recipe.params,
      recipe.enhancement,
      backend,
      defaultDecodeVae ?? current.decodeVae,
      presets,
    ),
    outputSubdir: recipe.output.subdir,
    outputFormat: recipe.output.format ?? current.outputFormat,
  };
}
