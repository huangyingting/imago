import { useEffect, useRef, useState } from "react";

import type {
  ComparisonOptions,
  ComparisonSamplingProfile,
  ComparisonSuite,
  ComparisonSweepMode,
  Sampler,
  Scheduler,
} from "../../../types/api";
import type {
  AdditionalConfigurationDraft,
  ComparisonLoraDraft,
  ComparisonPlannerMode,
} from "../domain";

/**
 * The comparison being planned: its configurations, suite or sweep
 * settings and sampling, with the rules that tie them to the service's
 * options. Hooks and panels take the whole planner rather than each field.
 */
export function useComparisonPlanner(options: ComparisonOptions | null) {
  const [kind, setKind] = useState<ComparisonPlannerMode>("suite");
  const [baseModel, setBaseModel] = useState("");
  const [targetModel, setTargetModel] = useState("");
  const [baseLoras, setBaseLoras] = useState<ComparisonLoraDraft[]>([]);
  const [targetLoras, setTargetLoras] = useState<ComparisonLoraDraft[]>([]);
  const [includeTargetConfiguration, setIncludeTargetConfiguration] = useState(true);
  const [additionalConfigurations, setAdditionalConfigurations] = useState<
    AdditionalConfigurationDraft[]
  >([]);
  const nextConfigurationKeyRef = useRef(1);
  // The template and built-in prompt start as the service lists first.
  const [templateId, setTemplateId] = useState("");
  const [sweepLoraId, setSweepLoraId] = useState("");
  const [sweepPromptMode, setSweepPromptMode] = useState<"builtin" | "custom">("builtin");
  const [sweepScenarioId, setSweepScenarioId] = useState("");
  const [sweepPrompt, setSweepPrompt] = useState("");
  const [sweepMode, setSweepMode] = useState<ComparisonSweepMode>("strength");
  const [sweepStart, setSweepStart] = useState(0);
  const [sweepEnd, setSweepEnd] = useState(1);
  const [sweepStep, setSweepStep] = useState(0.2);
  const [triggerStrength, setTriggerStrength] = useState(1);
  const [triggerWord, setTriggerWord] = useState("");
  const [sweepBatches, setSweepBatches] = useState(1);
  const [suiteSeedBatches, setSuiteSeedBatches] = useState<number>(1);
  const [strictAttribution, setStrictAttribution] = useState(false);
  const [protocol, setProtocol] = useState<ComparisonSuite>("quick");
  const [samplingProfile, setSamplingProfile] = useState<ComparisonSamplingProfile>("canonical");
  const [overrideSampling, setOverrideSampling] = useState(false);
  const [sampler, setSampler] = useState<Sampler>("");
  const [scheduler, setScheduler] = useState<Scheduler>("");
  // The chosen render size; the service's default until one is chosen.
  const [chosenSize, setSize] = useState<number | null>(null);
  const size = chosenSize ?? options?.limits.sizes[0] ?? 0;
  const [steps, setSteps] = useState(0);
  const [sensitiveOptIn, setSensitiveOptIn] = useState(false);

  // Until the comparison overrides it, sampling is the base model's own
  // published preset.
  const baseSampling = options?.model_sampling[baseModel]?.default;
  useEffect(() => {
    if (!baseSampling || overrideSampling) return;
    setSampler(baseSampling.sampler);
    setScheduler(baseSampling.scheduler);
    setSteps(baseSampling.steps);
  }, [baseSampling, overrideSampling]);
  // Robustness rotates the base model's own pairs; a model without them
  // compares canonically.
  const baseRobustness = options?.model_sampling[baseModel]?.robustness;
  useEffect(() => {
    if (baseRobustness === false && samplingProfile === "robustness") {
      setSamplingProfile("canonical");
    }
  }, [baseRobustness, samplingProfile]);

  return {
    kind, setKind,
    baseModel, setBaseModel,
    targetModel, setTargetModel,
    baseLoras, setBaseLoras,
    targetLoras, setTargetLoras,
    includeTargetConfiguration, setIncludeTargetConfiguration,
    additionalConfigurations, setAdditionalConfigurations,
    nextConfigurationKeyRef,
    templateId, setTemplateId,
    sweepLoraId, setSweepLoraId,
    sweepPromptMode, setSweepPromptMode,
    sweepScenarioId, setSweepScenarioId,
    sweepPrompt, setSweepPrompt,
    sweepMode, setSweepMode,
    sweepStart, setSweepStart,
    sweepEnd, setSweepEnd,
    sweepStep, setSweepStep,
    triggerStrength, setTriggerStrength,
    triggerWord, setTriggerWord,
    sweepBatches, setSweepBatches,
    suiteSeedBatches, setSuiteSeedBatches,
    strictAttribution, setStrictAttribution,
    protocol, setProtocol,
    samplingProfile, setSamplingProfile,
    overrideSampling, setOverrideSampling,
    sampler, setSampler,
    scheduler, setScheduler,
    size, setSize,
    steps, setSteps,
    sensitiveOptIn, setSensitiveOptIn,
  };
}

export type ComparisonPlanner = ReturnType<typeof useComparisonPlanner>;
