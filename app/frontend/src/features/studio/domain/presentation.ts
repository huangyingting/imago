import type { Locale, Translate } from "../../../i18n";
import { VISUAL_RELAY_MODES, type GenerationFormValues } from "../../../lib/generation";
import type { ComposerChoiceOption, ComposerOptions, SizePresetOption, VisualRelayMode } from "../../../types/api";
import { composerText } from "../text";

/** English source text of the suggested negative prompt; render it through the composer translator. */
export const NEGATIVE_PROMPT_SUGGESTION = "Artifacts, text, blur";

export function isActiveVisualRelayMode(
  mode: ComposerChoiceOption<VisualRelayMode>,
): mode is ComposerChoiceOption<Exclude<VisualRelayMode, "off">> {
  return mode.id !== "off";
}

function fallbackVisualRelayLabel(mode: VisualRelayMode): string {
  switch (mode) {
    case "off": return "Off";
    case "fast": return "Fast";
    case "fidelity": return "Fidelity";
  }
}

function visualRelayDescription(locale: Locale, mode: VisualRelayMode): string {
  switch (mode) {
    case "off": return composerText(locale, "Generate the requested image directly.");
    case "fast": return composerText(locale, "Faster. Preserves composition with a reference image and depth guidance.");
    case "fidelity": return composerText(locale, "Slower. Adds identity guidance to preserve the subject more closely.");
  }
}

export function composeVisualRelayModes(
  locale: Locale,
  options: ComposerChoiceOption<VisualRelayMode>[] | undefined,
): ComposerChoiceOption<VisualRelayMode>[] {
  const provided = new Map(
    (options ?? [])
      .filter((option) => VISUAL_RELAY_MODES.includes(option.id))
      .map((option) => [option.id, option] as const),
  );
  return VISUAL_RELAY_MODES
    .filter((mode) => mode === "off" || provided.get(mode)?.available !== false)
    .map((mode) => ({
      id: mode,
      label: composerText(locale, provided.get(mode)?.label.trim() || fallbackVisualRelayLabel(mode)),
      native_label: provided.get(mode)?.native_label,
      description: visualRelayDescription(locale, mode),
      available: provided.get(mode)?.available,
      compatible_models: provided.get(mode)?.compatible_models,
    }));
}

export function localizedImageError(error: string | null, t: Translate): string | null {
  if (error === "Choose a PNG, JPEG, or WebP image." || error === "The selected image is empty." || error === "Choose an image no larger than 20 MB.") {
    return t(error);
  }
  return error;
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
    (preset.settings.model_upscale?.enabled ?? false) === values.modelUpscaleEnabled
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
