import type { Locale } from "../../../i18n";
import type { GenerationFormValues } from "../../../lib/generation";
import type {
  ComposerChoiceOption,
  ComposerOptions,
  Recipe,
  SizePresetOption,
  VisualRelayMode,
} from "../../../types/api";
import { type ComposerTextParams, composerText } from "../text";

/** Resolve the Studio creation-mode ID a recipe belongs to, matching the backend's
 * ``infer_recipe_workflow`` when ``recipe.workflow`` is omitted. */
export function recipeWorkflowId(
  recipe: Recipe,
  fallbackWorkflowId = "text-to-image",
): string {
  if (recipe.workflow) return recipe.workflow;
  if (
    recipe.params.visual_relay_mode &&
    recipe.params.visual_relay_mode !== "off"
  ) {
    return "visual-guidance";
  }
  return fallbackWorkflowId;
}

/** English source text of the suggested negative prompt; render it through the composer translator. */
export const NEGATIVE_PROMPT_SUGGESTION = "Artifacts, text, blur";

/** The English name the service publishes for ``id`` in ``labels``; an ID
 * without one shows itself. */
export function publishedLabel(labels: Record<string, string> | undefined, id: string): string {
  return labels?.[id] ?? id;
}

/** The name of output ``format``. */
export function outputFormatName(format: string): string {
  return format === "jpg" ? "JPEG" : format.toUpperCase();
}

export function isActiveVisualRelayMode(
  mode: ComposerChoiceOption<VisualRelayMode>,
): mode is ComposerChoiceOption<Exclude<VisualRelayMode, "off">> {
  return mode.id !== "off";
}

/** The relay modes the server publishes, ``off`` first, with their text
translated; without options only ``off`` is offered. */
export function composeVisualRelayModes(
  locale: Locale,
  options: ComposerChoiceOption<VisualRelayMode>[] | undefined,
): ComposerChoiceOption<VisualRelayMode>[] {
  const provided = options?.length
    ? options
    : [{ id: "off", label: "Off", description: "Generate the requested image directly.", available: true }];
  return provided
    .filter((option) => option.id === "off" || option.available !== false)
    .map((option) => ({
      ...option,
      label: composerText(locale, option.label.trim() || option.id),
      description: composerText(locale, option.description ?? ""),
    }));
}

export function sizeKey(width: number | string, height: number | string): string {
  return `${width}x${height}`;
}

export function matchingSize(sizes: SizePresetOption[], width: string, height: string): SizePresetOption | null {
  return sizes.find((preset) => String(preset.width) === width && String(preset.height) === height) ?? null;
}

export function matchingEnhancementType(
  presets: NonNullable<ComposerOptions["enhancement"]>["presets"],
  values: GenerationFormValues,
) {
  const matches = (preset: (typeof presets)[number]) =>
    preset.settings.model_upscale.enabled === values.modelUpscaleEnabled
    && preset.settings.tiled_redraw.enabled === values.tiledRedrawEnabled
    && preset.settings.seedvr2.enabled === values.seedvr2Enabled
    && preset.settings.blend.enabled === values.blendEnabled;
  return presets.find((preset) => preset.id === values.enhancementPreset && matches(preset))
    ?? presets.find(matches);
}

export function enhancementTypeFields(
  presets: NonNullable<ComposerOptions["enhancement"]>["presets"],
  values: GenerationFormValues,
): Pick<GenerationFormValues, "enhancementPreset" | "enhancementRevision"> {
  const type = matchingEnhancementType(presets, values);
  return {
    enhancementPreset: type?.id ?? "custom",
    enhancementRevision: type
      ? type.id === values.enhancementPreset && values.enhancementRevision
        ? values.enhancementRevision : String(type.revision)
      : "",
  };
}

export function remapFraming(values: GenerationFormValues, fromSizes: SizePresetOption[], toSizes: SizePresetOption[]): GenerationFormValues {
  if (matchingSize(toSizes, values.width, values.height) || toSizes.length === 0) return values;
  const ratio = matchingSize(fromSizes, values.width, values.height)?.ratio;
  const target = toSizes.find((preset) => preset.ratio === ratio) ?? toSizes.find((preset) => preset.ratio === "1:1") ?? toSizes[0];
  return { ...values, width: String(target.width), height: String(target.height) };
}

type SummaryText = (key: string, params?: ComposerTextParams) => string;

/** The base generation section's one-line summary: workflow, INT8 Turbo
 * when the model is not already INT8, steps, sampler / scheduler and CFG. */
export function generationSummary(
  values: GenerationFormValues,
  { workflowLabel, quantizedModel, steps }: { workflowLabel: string | null; quantizedModel: boolean; steps: string | number },
  text: SummaryText,
): string {
  return [
    workflowLabel ? text(workflowLabel) : null,
    values.accelerationMode === "turbo" && !quantizedModel ? text("INT8 Turbo") : null,
    text("{count} steps", { count: steps }),
    `${values.sampler || text("loading")} / ${values.scheduler || text("loading")}`,
    `CFG ${values.cfg || text("loading")}`,
  ]
    .filter(Boolean)
    .join(" · ");
}

/** The image enhancements section's one-line summary. */
export function finishingSummary(
  values: GenerationFormValues,
  restorationLabels: Record<string, string> | undefined,
  text: SummaryText,
): string {
  return [
    values.finalCleanup ? text("Artifact cleanup") : "",
    values.restorationMode !== "off" ? text(publishedLabel(restorationLabels, values.restorationMode)) : "",
    values.tonalBalance ? text("Tonal correction") : "",
    values.dlss5Enabled
      ? text(values.dlss5Position === "before-upscale" ? "DLSS 5 before upscaling" : "DLSS 5")
      : "",
  ].filter(Boolean).join(" · ") || text("Optional enhancements");
}
