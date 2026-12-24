import { useMemo } from "react";
import type {
  ComparisonLoraTarget,
  ComparisonOptions,
  ComparisonPrompt,
  ComparisonSubmission,
} from "../../../types/api";
import {
  configurationSignature,
} from "../domain";
import type { ComparisonPlanner } from "./useComparisonPlanner";

export interface UseComparisonDraftInputs {
  /** The comparison being planned. */
  planner: ComparisonPlanner;
  includeSensitive: boolean;
  options: ComparisonOptions | null;
  sensitiveRequired: boolean;
  sweepScenario: ComparisonPrompt | null;
  sweepTarget: ComparisonLoraTarget | null;
}

/** Builds the comparison request the planner currently describes. */
export function useComparisonDraft({
  planner,
  includeSensitive,
  options,
  sensitiveRequired,
  sweepScenario,
  sweepTarget,
}: UseComparisonDraftInputs) {
  const {
    additionalConfigurations,
    baseLoras,
    baseModel,
    includeTargetConfiguration,
    kind,
    overrideSampling,
    protocol,
    sampler,
    samplingProfile,
    scheduler,
    sensitiveOptIn,
    size,
    steps,
    strictAttribution,
    suiteSeedBatches,
    sweepBatches,
    sweepEnd,
    sweepMode,
    sweepPrompt,
    sweepPromptMode,
    sweepStart,
    sweepStep,
    targetLoras,
    targetModel,
    templateId,
    triggerStrength,
    triggerWord,
  } = planner;
  const suiteConfigurations = useMemo(
    () => [
      {
        key: "baseline",
        model: baseModel,
        loras: baseLoras,
      },
      ...(includeTargetConfiguration
        ? [{
            key: "candidate",
            model: targetModel,
            loras: targetLoras,
          }]
        : []),
      ...additionalConfigurations,
    ],
    [
      additionalConfigurations,
      baseLoras,
      baseModel,
      includeTargetConfiguration,
      targetLoras,
      targetModel,
    ],
  );
  const configurationSignatures = suiteConfigurations.map(
    (configuration) =>
      configurationSignature(configuration.model, configuration.loras),
  );
  const configurationsDiffer =
    new Set(configurationSignatures).size === configurationSignatures.length;

  const draft = useMemo<ComparisonSubmission | null>(() => {
    if (
      !options
      || !baseModel
      || (sensitiveRequired && !sensitiveOptIn)
    ) {
      return null;
    }
    const renderSettings = {
      sampling_profile:
        kind === "suite" ? samplingProfile : ("canonical" as const),
      width: size,
      height: size,
      include_sensitive: includeSensitive,
      ...(overrideSampling ? { sampler, scheduler, steps } : {}),
    };
    if (kind === "suite") {
      if (
        !templateId
        || !configurationsDiffer
        || suiteConfigurations.some((configuration) => !configuration.model)
      ) {
        return null;
      }
      const suiteSettings = {
        ...renderSettings,
        kind,
        protocol,
        seed_batches: suiteSeedBatches,
        ...(strictAttribution ? { strict_attribution: true } : {}),
        template_id: templateId,
      };
      return {
        ...suiteSettings,
        configurations: suiteConfigurations.map((configuration) => ({
          model: configuration.model,
          loras: configuration.loras,
        })),
      };
    }
    if (
      !sweepTarget
      || baseLoras.some((selection) => selection.id === sweepTarget.id)
      || (sweepPromptMode === "builtin"
        ? !sweepScenario
        : !sweepPrompt.trim())
    ) {
      return null;
    }
    if (
      sweepMode === "trigger-isolation"
      && !sweepTarget.trigger_words.includes(triggerWord)
    ) {
      return null;
    }
    const sweepCommon = {
      ...renderSettings,
      kind,
      base_model: baseModel,
      base_loras: baseLoras,
      sweep_lora: sweepTarget.id,
      ...(sweepPromptMode === "builtin"
        ? { scenario_ids: [sweepScenario!.id] }
        : { prompt: sweepPrompt.trim() }),
      seed_batches: sweepBatches,
    };
    return sweepMode === "trigger-isolation"
      ? {
          ...sweepCommon,
          sweep_mode: "trigger-isolation",
          trigger_strength: triggerStrength,
          trigger_word: triggerWord,
        }
      : {
          ...sweepCommon,
          sweep_mode: "strength",
          strength_start: sweepStart,
          strength_end: sweepEnd,
          strength_step: sweepStep,
        };
  }, [
    baseLoras,
    baseModel,
    configurationsDiffer,
    includeSensitive,
    kind,
    options,
    overrideSampling,
    protocol,
    sampler,
    samplingProfile,
    scheduler,
    sensitiveOptIn,
    sensitiveRequired,
    size,
    steps,
    strictAttribution,
    suiteConfigurations,
    suiteSeedBatches,
    sweepBatches,
    sweepEnd,
    sweepPrompt,
    sweepPromptMode,
    sweepScenario,
    sweepMode,
    sweepStart,
    sweepStep,
    sweepTarget,
    triggerStrength,
    triggerWord,
    targetLoras,
    targetModel,
    templateId,
  ]);
  const draftKey = useMemo(
    () => draft ? JSON.stringify(draft) : null,
    [draft],
  );

  return {
    configurationsDiffer,
    draft,
    draftKey,
  };
}
