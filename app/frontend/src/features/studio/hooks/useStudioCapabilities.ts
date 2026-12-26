import { useMemo, useRef } from "react";

import type { Locale } from "../../../i18n";
import {
  composerWorkflow,
  loraCollectionsFor,
  resolveBackendCapabilities,
  validateGenerationSettings,
  type GenerationFormValues,
  type VisualGuidanceSource,
} from "../../../lib/generation";
import type {
  ComposerChoiceOption,
  ComposerOptions,
  IdentityReference,
  VisualRelayMode,
} from "../../../types/api";
import {
  createLocalizedLoraCatalog,
  loraTriggerBuckets,
} from "../conditioning/catalog";
import {
  carriedModelPresetSizes,
  matchingModelPreset,
} from "../domain/modelPresets";
import {
  composeVisualRelayModes,
  isActiveVisualRelayMode,
  matchingEnhancementType,
  matchingSize,
} from "../domain/presentation";
import { planPromptQueue } from "../domain/promptQueue";
import type { ComposerTextParams } from "../text";

export interface UseStudioCapabilitiesInput {
  c: (key: string, params?: ComposerTextParams) => string;
  locale: Locale;
  options: ComposerOptions | null;
  values: GenerationFormValues;
  queueEachLine: boolean;
  visualGuidanceSource: VisualGuidanceSource;
  structureReference: IdentityReference | null;
  styleReferenceEnabled: boolean;
  styleReferences: IdentityReference[];
  unavailableStyleReferenceIds: ReadonlySet<string>;
}

/**
 * Derives backend capabilities, active sizes, prompt queue validation, and
 * localized LoRA catalog slices for the Studio composer.
 */
export function useStudioCapabilities({
  c,
  locale,
  options,
  values,
  queueEachLine,
  visualGuidanceSource,
  structureReference,
  styleReferenceEnabled,
  styleReferences,
  unavailableStyleReferenceIds,
}: UseStudioCapabilitiesInput) {
  const selectedBackend = options?.model_backends[values.model];
  const redrawBackend =
    options?.model_backends[values.tiledRedrawModel || values.model];
  const limits = options?.limits;
  const backendCaps = resolveBackendCapabilities(selectedBackend);
  const activeWorkflowPreset =
    backendCaps.hasWorkflows && values.workflow !== "standard"
      ? composerWorkflow(selectedBackend, values.workflow)
      : undefined;
  const latentControlsAvailable = backendCaps.supportsRefine;
  const loraControlsAvailable = backendCaps.supportsLoras;
  const cfgAvailable = backendCaps.supportsCfg;
  const negativeGuidanceAvailable = backendCaps.supportsNegativeGuidance;

  const structureControlCapability = options?.structure_control;
  const styleReferenceCapability = options?.style_reference;
  const styleReferenceAvailable = styleReferenceCapability?.available === true;
  const { styleReferenceCharacterPaths, styleReferenceCompatiblePaths } =
    useMemo(() => {
      const characterPaths = new Set<string>();
      const compatiblePaths = new Set<string>();
      for (const collection of options?.lora_collections ?? []) {
        for (const item of collection.items) {
          if (collection.kind === "character") {
            characterPaths.add(item.path);
            compatiblePaths.add(item.path);
          } else if (item.compatibility.style_reference === true) {
            compatiblePaths.add(item.path);
          }
        }
      }
      return {
        styleReferenceCharacterPaths: characterPaths,
        styleReferenceCompatiblePaths: compatiblePaths,
      };
    }, [options?.lora_collections]);

  const structureControlModes = useMemo(() => {
    if (!structureControlCapability?.available) return [];
    return structureControlCapability.modes
      .filter(
        (mode) =>
          mode.available !== false &&
          mode.compatible_models.includes(values.model),
      )
      .map((mode) => ({
        ...mode,
        label: c(mode.label),
        description: c(mode.description),
      }));
  }, [c, structureControlCapability, values.model]);
  const structureControlAvailable = structureControlModes.some(
    (mode) => mode.id === values.structureControlMode,
  );
  const structureControlSourceAvailable = structureControlModes.length > 0;
  const activeStructureReference =
    visualGuidanceSource === "reference" ? structureReference : null;

  const promptQueue = useMemo(
    () =>
      planPromptQueue(values, queueEachLine, locale, {
        backend: selectedBackend,
        redrawBackend,
        limits,
        structureControlAvailable,
        structureControlReference: activeStructureReference,
        styleReferenceAvailable,
        styleReferenceMaxImages: styleReferenceCapability?.max_images,
        styleReferenceEnabled,
        styleReferences,
        unavailableStyleReferenceIds,
        characterPaths: styleReferenceCharacterPaths,
        styleReferenceCompatiblePaths,
        promptStyles: options?.prompt_styles,
      }),
    [
      options?.prompt_styles,
      locale,
      structureControlAvailable,
      activeStructureReference,
      styleReferenceAvailable,
      styleReferenceCapability?.max_images,
      styleReferenceEnabled,
      styleReferenceCharacterPaths,
      styleReferenceCompatiblePaths,
      styleReferences,
      unavailableStyleReferenceIds,
      queueEachLine,
      values,
      selectedBackend,
      redrawBackend,
      limits,
    ],
  );
  const promptQueueOverLimit =
    queueEachLine &&
    limits !== undefined &&
    promptQueue.totalBytes > limits.max_multiline_prompt_bytes;
  const validation = promptQueue.validation;

  const settingsValidationValuesRef = useRef<GenerationFormValues>(values);
  const settingsOnlyKey = useMemo(() => {
    const { prompt: _prompt, ...rest } = values;
    return JSON.stringify(rest);
  }, [values]);
  settingsValidationValuesRef.current = values;
  const settingsValidation = useMemo(
    () =>
      validateGenerationSettings(
        settingsValidationValuesRef.current,
        locale,
        selectedBackend,
        limits,
        redrawBackend,
        options?.prompt_styles,
      ),
    [
      settingsOnlyKey,
      locale,
      selectedBackend,
      limits,
      redrawBackend,
      options?.prompt_styles,
    ],
  );

  const deploymentSizes = options?.sizes ?? [];
  const standardSizes = selectedBackend?.sizes ?? deploymentSizes;
  const visualRelayModes = useMemo(
    () => composeVisualRelayModes(locale, options?.visual_relay_modes),
    [locale, options?.visual_relay_modes],
  );
  const generatedVisualRelayModes = useMemo<
    ComposerChoiceOption<Exclude<VisualRelayMode, "off">>[]
  >(
    () =>
      options
        ? visualRelayModes
            .filter(isActiveVisualRelayMode)
            .filter(
              (mode) =>
                !mode.compatible_models ||
                mode.compatible_models.includes(values.model),
            )
        : [],
    [options, values.model, visualRelayModes],
  );
  const visualRelayPresets = options?.visual_relay_presets;
  const selectedEnhancementPreset = matchingEnhancementType(
    options?.enhancement.presets ?? [],
    values,
  );
  const matchedModelPreset = matchingModelPreset(
    selectedBackend,
    values,
    options,
  );
  const carriedModelSizes = carriedModelPresetSizes(selectedBackend, values);
  const carriedPresetSizes = options?.enhancement.presets
    .map((preset) => preset.sizes)
    .find(
      (presetSizes) =>
        presetSizes && matchingSize(presetSizes, values.width, values.height),
    );
  const sizes =
    matchedModelPreset?.sizes ??
    carriedModelSizes ??
    selectedBackend?.sizes ??
    selectedEnhancementPreset?.sizes ??
    carriedPresetSizes ??
    standardSizes;
  const selectedSize = matchingSize(sizes, values.width, values.height);

  const compatibleLoraCollections = useMemo(
    () => loraCollectionsFor(options?.lora_collections ?? [], selectedBackend),
    [options?.lora_collections, selectedBackend],
  );
  const stack = values.loras;
  const loraCatalog = useMemo(
    () => createLocalizedLoraCatalog(compatibleLoraCollections, locale),
    [compatibleLoraCollections, locale],
  );
  const {
    itemsByPath: semanticItemsByPath,
    characterItems,
    stackableItems,
    characterPaths,
  } = loraCatalog;
  const selectedCharacter =
    stack.find((entry) => characterPaths.has(entry.name)) ?? null;
  const styleStack = stack.filter((entry) => !characterPaths.has(entry.name));
  const activeStyleItems = styleReferenceEnabled
    ? stackableItems.filter((item) =>
        styleReferenceCompatiblePaths.has(item.path),
      )
    : stackableItems;
  const unusedStyles = activeStyleItems.filter(
    (item) => !stack.some((entry) => entry.name === item.path),
  );
  const triggerBuckets = loraTriggerBuckets(stack, semanticItemsByPath);

  return {
    selectedBackend,
    redrawBackend,
    limits,
    activeWorkflowPreset,
    latentControlsAvailable,
    loraControlsAvailable,
    cfgAvailable,
    negativeGuidanceAvailable,
    structureControlCapability,
    styleReferenceCapability,
    styleReferenceAvailable,
    styleReferenceCharacterPaths,
    styleReferenceCompatiblePaths,
    structureControlModes,
    structureControlAvailable,
    structureControlSourceAvailable,
    activeStructureReference,
    promptQueue,
    promptQueueOverLimit,
    validation,
    settingsValidation,
    deploymentSizes,
    standardSizes,
    visualRelayModes,
    generatedVisualRelayModes,
    visualRelayPresets,
    selectedEnhancementPreset,
    matchedModelPreset,
    sizes,
    selectedSize,
    stack,
    semanticItemsByPath,
    characterItems,
    characterPaths,
    selectedCharacter,
    styleStack,
    activeStyleItems,
    unusedStyles,
    triggerBuckets,
  };
}
