import {
  Ban,
  Maximize2,
  Palette,
  Save,
  SlidersHorizontal,
  UserRound,
  WandSparkles,
} from "lucide-react";
import { type ComponentType, useMemo } from "react";

import type { Locale } from "../../../i18n";
import {
  clampSteps,
  expectedOutputSize,
  outputSizeRules,
  type GenerationFormValues,
} from "../../../lib/generation";
import type {
  ComposerLimits,
  ComposerOptions,
  ModelBackend,
  ModelPresetOption,
  SizePresetOption,
  StudioWorkflowDefinition,
  WorkflowOption,
} from "../../../types/api";
import type { LocalizedLoraItem } from "../conditioning/catalog";
import { loraMetadataHint } from "../conditioning/triggers";
import { outputFormatName, sizeKey } from "../domain/presentation";
import {
  STUDIO_SETTINGS_GROUPS,
  type StudioSettingsGroup,
} from "../domain/sections";
import {
  PARAM_TAB_GROUPS,
  type ParameterTabId,
} from "../components/StudioSettingsOrder";
import type { ComposerTextParams } from "../text";

export interface UseStudioPresentationInput {
  c: (key: string, params?: ComposerTextParams) => string;
  locale: Locale;
  options: ComposerOptions | null;
  values: GenerationFormValues;
  selectedBackend: ModelBackend | undefined;
  redrawBackend: ModelBackend | undefined;
  limits: ComposerLimits | undefined;
  activeWorkflow: StudioWorkflowDefinition | null;
  activeWorkflowPreset: WorkflowOption | undefined;
  cfgAvailable: boolean;
  loraControlsAvailable: boolean;
  sizes: SizePresetOption[];
  selectedSize: SizePresetOption | null;
  selectedEnhancementPreset:
    | ComposerOptions["enhancement"]["presets"][number]
    | undefined;
  matchedModelPreset: ModelPresetOption | null;
  stack: GenerationFormValues["loras"];
  styleStack: GenerationFormValues["loras"];
  characterItems: LocalizedLoraItem[];
  selectedCharacter: GenerationFormValues["loras"][number] | null;
  semanticItemsByPath: ReadonlyMap<string, LocalizedLoraItem>;
  openSettings: ReadonlySet<StudioSettingsGroup>;
  activeParamTab: ParameterTabId;
  showAllParamTabs: boolean;
}

/**
 * Computes derived labels, summaries, tab badges, and model/framing options
 * displayed by StudioCanvasDock and StudioInspectorRail.
 */
export function useStudioPresentation({
  c,
  locale,
  options,
  values,
  selectedBackend,
  redrawBackend,
  limits,
  activeWorkflow,
  activeWorkflowPreset,
  cfgAvailable,
  loraControlsAvailable,
  sizes,
  selectedSize,
  selectedEnhancementPreset,
  matchedModelPreset,
  stack,
  styleStack,
  characterItems,
  selectedCharacter,
  semanticItemsByPath,
  openSettings,
  activeParamTab,
  showAllParamTabs,
}: UseStudioPresentationInput) {
  const stepsValue = clampSteps(
    Number(values.steps || Number.NaN),
    selectedBackend,
    values.workflow,
  );

  const sizeChoices = useMemo(() => {
    const listed = sizes.map((preset) => ({
      value: sizeKey(preset.width, preset.height),
      label: preset.ratio,
      icon: (
        <span
          className="ratio-glyph"
          data-ratio={preset.ratio}
          aria-hidden="true"
        />
      ),
    }));
    if (!selectedSize && values.width && values.height) {
      listed.push({
        value: sizeKey(values.width, values.height),
        label: c("Custom"),
        icon: (
          <span
            className="ratio-glyph"
            data-ratio="custom"
            aria-hidden="true"
          />
        ),
      });
    }
    return listed;
  }, [selectedSize, sizes, values.height, values.width, c]);

  const styleHint =
    limits && stack.length >= limits.max_loras
      ? c("Adapter stack full at {count}.", { count: limits.max_loras })
      : c("Selected visual styles are blended after character controls.");
  const characterSummary = selectedCharacter
    ? (semanticItemsByPath.get(selectedCharacter.name)?.label ??
      selectedCharacter.name.replace(/\.[^.]+$/, ""))
    : c("No character");
  const selectedCharacterItem = selectedCharacter
    ? semanticItemsByPath.get(selectedCharacter.name)
    : undefined;
  const characterHint =
    loraMetadataHint(selectedCharacterItem, locale) ??
    c("Select one named character and adjust its weight.");
  const styleSummary =
    styleStack.length === 0
      ? c("Base model")
      : c(styleStack.length === 1 ? "{count} style" : "{count} styles", {
          count: styleStack.length,
        });
  const guidanceSummary =
    values.negativeGuidanceStrength === ""
      ? c("Loading guidance")
      : Number(values.negativeGuidanceStrength) > 0
        ? c("Negative guidance {strength}", {
            strength: values.negativeGuidanceStrength,
          })
        : c("Negative guidance off");
  const outputFormatLabel = outputFormatName(values.outputFormat);
  const negativePromptInert =
    Boolean(activeWorkflow?.edit_mode) &&
    (Number(values.cfg) || 1) <= 1 &&
    !values.negativePrompt.trim();
  const visibleSettingsGroups = STUDIO_SETTINGS_GROUPS.filter((group) => {
    if (activeWorkflow && !activeWorkflow.sections.includes(group)) return false;
    if (group === "negative") return cfgAvailable && !negativePromptInert;
    if (!loraControlsAvailable && ["style", "character"].includes(group)) {
      return false;
    }
    if (group === "character") return characterItems.length > 0;
    return true;
  });
  const settingsVisible = (group: StudioSettingsGroup) =>
    visibleSettingsGroups.includes(group);
  const allVisibleSettingsOpen = visibleSettingsGroups.every((group) =>
    openSettings.has(group),
  );
  const finalSize = expectedOutputSize(
    values,
    outputSizeRules(limits, redrawBackend),
  );
  const imagePipelineSummary =
    values.editMode && values.editUseSourceSize
      ? `${c("Match source")} · ${c(selectedEnhancementPreset?.label ?? "Custom")}`
      : `${selectedSize?.ratio ?? c("Custom")} · ${c(
          selectedEnhancementPreset?.label ?? "Custom",
        )}${finalSize ? ` · ${finalSize.width} × ${finalSize.height}` : ""}`;

  const dockModelChoices =
    activeWorkflow?.models && activeWorkflow.models.length > 0
      ? activeWorkflow.models
      : (options?.models ?? []);
  const dockEffectiveModel = dockModelChoices.includes(values.model)
    ? values.model
    : (dockModelChoices[0] ?? values.model);
  const dockModelOptions = useMemo(
    () =>
      options
        ? dockModelChoices.map((name) => {
            const meta = options.model_backends[name];
            return {
              value: name,
              label: meta?.model_label ?? name,
              hint: meta?.model_badge || undefined,
              group: meta?.family_label,
            };
          })
        : [],
    [dockModelChoices, options],
  );
  const dockShowFraming = !(values.editMode && values.editUseSourceSize);
  const coreModelHint = selectedBackend?.description
    ? c(selectedBackend.description)
    : options
      ? c(
          dockModelChoices.length === 1
            ? "{count} base model is available on this machine."
            : "{count} base models are available on this machine.",
          { count: dockModelChoices.length },
        )
      : c("Filename or model ID only; paths are not accepted.");
  const coreModelPresets = selectedBackend?.model_presets ?? [];
  const coreModelPresetHint = matchedModelPreset
    ? matchedModelPreset.missing_loras?.length
      ? c(
          "{description} Optional preset LoRA is not installed on this worker and was skipped.",
          { description: c(matchedModelPreset.description) },
        )
      : c(matchedModelPreset.description)
    : c(
        "Quickly apply a tested resolution, sampling, and finishing preset for the selected model without changing your aspect ratio or style look.",
      );

  const paramTabDefs: ReadonlyArray<{
    id: ParameterTabId;
    label: string;
    icon: ComponentType<{ size?: number; "aria-hidden"?: boolean }>;
    count: number;
  }> = [
    {
      id: "generation",
      label: "Base generation",
      icon: SlidersHorizontal,
      count: activeWorkflowPreset ? 1 : 0,
    },
    {
      id: "style",
      label: "Style",
      icon: Palette,
      count: styleStack.length,
    },
    {
      id: "character",
      label: "Character",
      icon: UserRound,
      count: selectedCharacter ? 1 : 0,
    },
    {
      id: "upscale",
      label: "Refine & upscale",
      icon: Maximize2,
      count:
        (values.seedvr2Enabled ? 1 : 0) +
        (values.blendEnabled ? 1 : 0) +
        (values.modelUpscaleEnabled ? 1 : 0) +
        (values.tiledRedrawEnabled ? 1 : 0) +
        (values.colorMatchEnabled ? 1 : 0),
    },
    {
      id: "finishing",
      label: "Image enhancements",
      icon: WandSparkles,
      count:
        (values.dlss5Enabled ? 1 : 0) +
        (values.finalCleanup ? 1 : 0) +
        (values.restorationMode && values.restorationMode !== "off" ? 1 : 0) +
        (values.tonalBalance ? 1 : 0),
    },
    {
      id: "negative",
      label: "Negative prompt",
      icon: Ban,
      count:
        (values.negativePrompt.trim() ? 1 : 0) +
        (Number(values.negativeGuidanceStrength) > 0 ? 1 : 0),
    },
    {
      id: "delivery",
      label: "Saving",
      icon: Save,
      count: values.outputSubdir.trim() ? 1 : 0,
    },
  ];
  const visibleParamTabs = paramTabDefs.filter((tab) =>
    PARAM_TAB_GROUPS[tab.id].some((group) => settingsVisible(group)),
  );
  const effectiveParamTab: ParameterTabId = visibleParamTabs.some(
    (tab) => tab.id === activeParamTab,
  )
    ? activeParamTab
    : (visibleParamTabs[0]?.id ?? "generation");
  const allParamsExpanded = allVisibleSettingsOpen && showAllParamTabs;
  const activeModelLabel =
    dockModelOptions.find((item) => item.value === dockEffectiveModel)?.label ??
    dockEffectiveModel;
  const activeSizeChoice = sizeChoices.find(
    (choice) => choice.value === sizeKey(values.width, values.height),
  );
  const collapsedSummaryText = [
    activeModelLabel,
    matchedModelPreset ? c(matchedModelPreset.label) : null,
    dockShowFraming ? activeSizeChoice?.label : null,
    finalSize ? `${finalSize.width} × ${finalSize.height}` : null,
  ]
    .filter(Boolean)
    .join(" · ");

  return {
    stepsValue,
    sizeChoices,
    styleHint,
    characterSummary,
    selectedCharacterItem,
    characterHint,
    styleSummary,
    guidanceSummary,
    outputFormatLabel,
    visibleSettingsGroups,
    settingsVisible,
    allVisibleSettingsOpen,
    finalSize,
    imagePipelineSummary,
    dockEffectiveModel,
    dockModelOptions,
    dockShowFraming,
    coreModelHint,
    coreModelPresets,
    coreModelPresetHint,
    visibleParamTabs,
    effectiveParamTab,
    allParamsExpanded,
    collapsedSummaryText,
  };
}
