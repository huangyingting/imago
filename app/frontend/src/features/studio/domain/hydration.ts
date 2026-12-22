import {
  clampSteps,
  compatibleDecodeVae,
  generationFormFromEnhancement,
  type GenerationFormValues,
} from "../../../lib/generation";
import type {
  ComposerOptions,
  EnhancementSettings,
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

/** The form fields saved settings set: the defaults' or a recipe's params
 * and enhancement. A decode VAE the params leave out falls back to
 * ``decodeVae`` where the model lists it. */
function formFromSettings(
  current: GenerationFormValues,
  params: GenerationDefaults["params"] | Recipe["params"],
  enhancement: EnhancementSettings | undefined,
  backend: ModelBackend | undefined,
  decodeVae: string | undefined,
  presets: ComposerOptions["visual_relay_presets"],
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
    loras: structuredClone(params.loras),
    ...(enhancement ? generationFormFromEnhancement(enhancement) : {}),
  };
}

export function formFromDefaults(
  current: GenerationFormValues,
  defaults: GenerationDefaults,
): GenerationFormValues {
  const { options } = defaults;
  return {
    ...formFromSettings(
      current,
      defaults.params,
      defaults.enhancement,
      options.model_backends?.[defaults.params.model],
      current.decodeVae,
      options.visual_relay_presets,
    ),
    prompt: defaults.prompt,
    ...(options.structure_control
      ? {
          structureControlType: options.structure_control.default_type,
          structureControlMode: options.structure_control.default_mode ?? "fast",
          structureControlStrength: String(options.structure_control.default_strength),
        }
      : {}),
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
