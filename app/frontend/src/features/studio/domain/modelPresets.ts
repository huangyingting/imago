import type { GenerationFormValues } from "../../../lib/generation";
import {
  defaultRedrawFields,
  dlss5FormValues,
  generationFormFromEnhancement,
} from "../../../lib/generation/form";
import type {
  ComposerOptions,
  LoraCollectionItem,
  LoraSelection,
  ModelBackend,
  ModelPresetLoraOption,
  ModelPresetOption,
  SizePresetOption,
} from "../../../types/api";
import { initialLoraTriggers } from "../conditioning/triggers";
import {
  matchingEnhancementType,
  matchingSize,
  remapFraming,
} from "./presentation";

const TOGGLE_FIELDS = {
  magic_prompt: "magicPrompt",
  vae_degrid: "vaeDegrid",
  snapback: "snapback",
} as const satisfies Record<string, keyof GenerationFormValues>;

type KnownToggleKey = keyof typeof TOGGLE_FIELDS;

function isKnownToggle(key: string): key is KnownToggleKey {
  return key in TOGGLE_FIELDS;
}

function installedLoraMap(
  options: ComposerOptions | null,
): Map<string, LoraCollectionItem> {
  const map = new Map<string, LoraCollectionItem>();
  for (const collection of options?.lora_collections ?? []) {
    for (const item of collection.items) {
      map.set(item.path, item);
    }
  }
  return map;
}

/** Preset LoRAs available on this worker (omitting any missing optional LoRA). */
export function availablePresetLoras(
  preset: ModelPresetOption,
  options: ComposerOptions | null,
): ModelPresetLoraOption[] | null {
  if (preset.loras === null) return null;
  if (!options) return preset.loras;
  const catalog = installedLoraMap(options);
  return preset.loras.filter((entry) => catalog.has(entry.name));
}

function lorasMatch(
  actual: LoraSelection[],
  expected: ModelPresetLoraOption[],
): boolean {
  if (actual.length !== expected.length) return false;
  return expected.every(
    (item, index) =>
      actual[index]?.name === item.name &&
      Math.abs((actual[index]?.strength ?? Number.NaN) - item.strength) < 1e-6,
  );
}

function targetSizesForPreset(
  preset: ModelPresetOption,
  backend: ModelBackend,
  options: ComposerOptions | null,
): SizePresetOption[] | null {
  if (preset.sizes && preset.sizes.length > 0) return preset.sizes;
  if (preset.megapixels != null || preset.long_side != null) {
    const fallback = backend.sizes ?? options?.sizes;
    return fallback && fallback.length > 0 ? fallback : null;
  }
  return null;
}

/** Whether ``values`` currently matches every setting declared by ``preset``. */
export function presetMatchesValues(
  preset: ModelPresetOption,
  backend: ModelBackend,
  values: GenerationFormValues,
  options: ComposerOptions | null,
): boolean {
  if (preset.workflow != null && values.workflow !== preset.workflow) {
    return false;
  }
  if (preset.steps != null && Number(values.steps) !== preset.steps) {
    return false;
  }
  if (
    preset.cfg != null &&
    Math.abs(Number(values.cfg) - preset.cfg) >= 1e-6
  ) {
    return false;
  }
  if (preset.sampler != null && values.sampler !== preset.sampler) {
    return false;
  }
  if (preset.scheduler != null && values.scheduler !== preset.scheduler) {
    return false;
  }
  const expectedSizes = targetSizesForPreset(preset, backend, options);
  if (
    expectedSizes !== null &&
    !matchingSize(expectedSizes, values.width, values.height)
  ) {
    return false;
  }
  if (
    preset.negative_prompt != null &&
    backend.guidance_modes.includes("cfg") &&
    values.negativePrompt.trim() !== preset.negative_prompt.trim()
  ) {
    return false;
  }
  if (
    preset.prompt_adherence_strength != null &&
    backend.features.includes("prompt_adherence") &&
    Math.abs(
      Number(values.promptAdherenceStrength || "0") -
        preset.prompt_adherence_strength,
    ) >= 1e-6
  ) {
    return false;
  }
  const expectedLoras = availablePresetLoras(preset, options);
  if (expectedLoras !== null && !lorasMatch(values.loras, expectedLoras)) {
    return false;
  }
  if (preset.enhancement_preset != null && options) {
    const activeEnhancement = matchingEnhancementType(
      options.enhancement.presets,
      values,
    );
    if (activeEnhancement?.id !== preset.enhancement_preset) {
      return false;
    }
  }
  for (const [key, expected] of Object.entries(preset.toggles ?? {})) {
    if (!isKnownToggle(key)) continue;
    const field = TOGGLE_FIELDS[key];
    if (Boolean(values[field]) !== expected) {
      return false;
    }
  }
  return true;
}

/** First declared preset of ``backend`` that matches ``values``, or ``null``. */
export function matchingModelPreset(
  backend: ModelBackend | undefined,
  values: GenerationFormValues,
  options: ComposerOptions | null,
): ModelPresetOption | null {
  if (!backend?.model_presets?.length) return null;
  return (
    backend.model_presets.find((preset) =>
      presetMatchesValues(preset, backend, values, options),
    ) ?? null
  );
}

/** If the current canvas matches one of ``backend``'s preset size tables, keep
 * that resolution tier active in the Framing selector even after tweaking steps
 * or other parameters. */
export function carriedModelPresetSizes(
  backend: ModelBackend | undefined,
  values: GenerationFormValues,
): SizePresetOption[] | undefined {
  for (const preset of backend?.model_presets ?? []) {
    if (preset.sizes && matchingSize(preset.sizes, values.width, values.height)) {
      return preset.sizes;
    }
  }
  return undefined;
}

function snapDimension(
  raw: number,
  multiple: number,
  minDimension: number,
  maxDimension: number,
): number {
  const minVal = Math.max(multiple, minDimension);
  const snapped = Math.round(raw / multiple) * multiple;
  return Math.min(maxDimension, Math.max(minVal, snapped));
}

function scaleCustomDimensions(
  values: GenerationFormValues,
  preset: ModelPresetOption,
  backend: ModelBackend,
): { width: string; height: string } | null {
  const width = Number(values.width);
  const height = Number(values.height);
  if (!Number.isFinite(width) || !Number.isFinite(height) || width <= 0 || height <= 0) {
    return null;
  }
  const multiple = backend.resolution.multiple || 16;
  const { min_dimension: minDim, max_dimension: maxDim, max_pixels: maxPixels } = backend.resolution;
  let targetW = width;
  let targetH = height;
  if (preset.megapixels != null) {
    const scale = Math.sqrt((preset.megapixels * 1_000_000) / (width * height));
    targetW = width * scale;
    targetH = height * scale;
  } else if (preset.long_side != null) {
    const scale = preset.long_side / Math.max(width, height);
    targetW = width * scale;
    targetH = height * scale;
  } else {
    return null;
  }
  let snappedW = snapDimension(targetW, multiple, minDim, maxDim);
  let snappedH = snapDimension(targetH, multiple, minDim, maxDim);
  if (maxPixels > 0 && snappedW * snappedH > maxPixels) {
    const clampScale = Math.sqrt(maxPixels / (snappedW * snappedH));
    snappedW = Math.max(multiple, Math.floor((snappedW * clampScale) / multiple) * multiple);
    snappedH = Math.max(multiple, Math.floor((snappedH * clampScale) / multiple) * multiple);
  }
  return { width: String(snappedW), height: String(snappedH) };
}

/** Apply ``preset`` onto ``values`` without touching prompt, style look, seed,
 * output settings, or DLSS 5 controls. */
export function applyModelPreset(
  values: GenerationFormValues,
  preset: ModelPresetOption,
  backend: ModelBackend,
  options: ComposerOptions | null,
  currentSizes: SizePresetOption[],
): GenerationFormValues {
  let next: GenerationFormValues = { ...values };

  const targetSizes = targetSizesForPreset(preset, backend, options);
  if (targetSizes) {
    if (matchingSize(currentSizes, next.width, next.height) || matchingSize(targetSizes, next.width, next.height)) {
      next = remapFraming(next, currentSizes, targetSizes);
    } else {
      const scaled = scaleCustomDimensions(next, preset, backend);
      next = scaled ? { ...next, ...scaled } : remapFraming(next, currentSizes, targetSizes);
    }
  }

  if (preset.workflow != null) next.workflow = preset.workflow;
  if (preset.steps != null) next.steps = String(preset.steps);
  if (preset.cfg != null) next.cfg = String(preset.cfg);
  if (preset.sampler != null) next.sampler = preset.sampler;
  if (preset.scheduler != null) next.scheduler = preset.scheduler;

  if (preset.negative_prompt != null && backend.guidance_modes.includes("cfg")) {
    next.negativePrompt = preset.negative_prompt;
  }
  if (preset.prompt_adherence_strength != null && backend.features.includes("prompt_adherence")) {
    next.promptAdherenceStrength = String(preset.prompt_adherence_strength);
  } else if (
    preset.workflow != null &&
    backend.composer.workflows
      .find((entry) => entry.id === preset.workflow)
      ?.unsupported?.includes("prompt_adherence")
  ) {
    next.promptAdherenceStrength = "0";
  }
  if (
    preset.workflow != null &&
    backend.composer.workflows
      .find((entry) => entry.id === preset.workflow)
      ?.unsupported?.includes("negative_guidance")
  ) {
    next.negativeGuidanceStrength = "0";
  }

  if (preset.loras !== null) {
    const catalog = installedLoraMap(options);
    const available = availablePresetLoras(preset, options) ?? [];
    next.loras = available.map((entry) => {
      const catalogItem = catalog.get(entry.name);
      return {
        name: entry.name,
        strength: entry.strength,
        triggers: catalogItem ? initialLoraTriggers(catalogItem) : [],
      };
    });
  }

  if (preset.enhancement_preset != null && options) {
    const enhancementPreset = options.enhancement.presets.find(
      (entry) => entry.id === preset.enhancement_preset,
    );
    if (enhancementPreset) {
      next = {
        ...next,
        ...generationFormFromEnhancement(enhancementPreset.settings),
        ...dlss5FormValues(values),
      };
      if (next.tiledRedrawEnabled && !next.tiledRedrawModel) {
        next = { ...next, ...defaultRedrawFields(backend, options, next.width, next.height) };
      }
    }
  }

  for (const [key, enabled] of Object.entries(preset.toggles ?? {})) {
    if (!isKnownToggle(key)) continue;
    const field = TOGGLE_FIELDS[key];
    next = { ...next, [field]: enabled };
  }

  return next;
}
