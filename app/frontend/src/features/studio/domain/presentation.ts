import type { Locale, Translate } from "../../../i18n";
import type { GenerationFormValues } from "../../../lib/generation";
import type { ComposerChoiceOption, ComposerOptions, SizePresetOption, VisualRelayMode } from "../../../types/api";
import { composerText } from "../text";

/** English source text of the suggested negative prompt; render it through the composer translator. */
export const NEGATIVE_PROMPT_SUGGESTION = "Artifacts, text, blur";

/** Studio names for the restoration modes the service publishes in
 * ``options.limits.restoration_modes``; another mode shows its ID. */
const RESTORATION_MODE_LABELS: Record<string, string> = {
  off: "Off",
  "smart-sharpen": "Smart sharpen",
  "scunet-real-psnr": "SCUNet quality",
  "scunet-real-gan": "SCUNet texture",
  "dncnn-color-blind": "DnCNN fast",
};

/** English source text naming restoration ``mode``. */
export function restorationModeLabel(mode: string): string {
  return RESTORATION_MODE_LABELS[mode] ?? mode;
}

/** Studio names for the DLSS 5 positions the service publishes in
 * ``options.limits.enhancement.dlss5.positions``. */
const DLSS5_POSITION_LABELS: Record<string, string> = {
  final: "Final step",
  "before-upscale": "Before upscaling",
};

/** English source text naming DLSS 5 ``position``. */
export function dlss5PositionLabel(position: string): string {
  return DLSS5_POSITION_LABELS[position] ?? position;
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
