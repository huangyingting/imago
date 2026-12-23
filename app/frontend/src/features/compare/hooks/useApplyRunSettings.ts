import type { Translate } from "../../../i18n";
import type { Dispatch, RefObject, SetStateAction } from "react";
import type { NotificationInput } from "../../../hooks/useNotifications";
import type {
  ComparisonOptions,
  ComparisonRun,
  ComparisonSamplingProfile,
  ComparisonSuite,
  ComparisonSweepMode,
} from "../../../types/api";
import {
  type AdditionalConfigurationDraft,
  type ComparisonLoraDraft,
  type ComparisonPlannerMode,
  runConfigurations,
} from "../domain";

export interface UseApplyRunSettingsInputs {
  lastPromptTargetRef: RefObject<string>;
  lastSweepTargetRef: RefObject<string>;
  maxSuiteSeedBatches: number | undefined;
  nextConfigurationKeyRef: RefObject<number>;
  onNotify: (input: NotificationInput) => void;
  options: ComparisonOptions | null;
  run: ComparisonRun | null;
  setAdditionalConfigurations: Dispatch<SetStateAction<AdditionalConfigurationDraft[]>>;
  setBaseLoras: Dispatch<SetStateAction<ComparisonLoraDraft[]>>;
  setBaseModel: Dispatch<SetStateAction<string>>;
  setIncludeTargetConfiguration: Dispatch<SetStateAction<boolean>>;
  setKind: Dispatch<SetStateAction<ComparisonPlannerMode>>;
  setOverrideSampling: Dispatch<SetStateAction<boolean>>;
  setProtocol: Dispatch<SetStateAction<ComparisonSuite>>;
  setRunMenuOpen: Dispatch<SetStateAction<boolean>>;
  setSampler: Dispatch<SetStateAction<string>>;
  setSamplingProfile: Dispatch<SetStateAction<ComparisonSamplingProfile>>;
  setScheduler: Dispatch<SetStateAction<string>>;
  setSensitiveOptIn: Dispatch<SetStateAction<boolean>>;
  setSidebarOpen: Dispatch<SetStateAction<boolean>>;
  setSidebarTab: Dispatch<SetStateAction<"new" | "recent">>;
  setSize: Dispatch<SetStateAction<number | null>>;
  setSteps: Dispatch<SetStateAction<number>>;
  setStrictAttribution: Dispatch<SetStateAction<boolean>>;
  setSuiteSeedBatches: Dispatch<SetStateAction<number>>;
  setSweepBatches: Dispatch<SetStateAction<number>>;
  setSweepEnd: Dispatch<SetStateAction<number>>;
  setSweepLoraId: Dispatch<SetStateAction<string>>;
  setSweepMode: Dispatch<SetStateAction<ComparisonSweepMode>>;
  setSweepPrompt: Dispatch<SetStateAction<string>>;
  setSweepPromptMode: Dispatch<SetStateAction<"builtin" | "custom">>;
  setSweepScenarioId: Dispatch<SetStateAction<string>>;
  setSweepStart: Dispatch<SetStateAction<number>>;
  setSweepStep: Dispatch<SetStateAction<number>>;
  setTargetLoras: Dispatch<SetStateAction<ComparisonLoraDraft[]>>;
  setTargetModel: Dispatch<SetStateAction<string>>;
  setTemplateId: Dispatch<SetStateAction<string>>;
  setTriggerStrength: Dispatch<SetStateAction<number>>;
  setTriggerWord: Dispatch<SetStateAction<string>>;
  t: Translate;
}

/** Reapplies a stored run's models, LoRAs, template, and render settings to the planner. */
export function useApplyRunSettings({
  lastPromptTargetRef,
  lastSweepTargetRef,
  maxSuiteSeedBatches,
  nextConfigurationKeyRef,
  onNotify,
  options,
  run,
  setAdditionalConfigurations,
  setBaseLoras,
  setBaseModel,
  setIncludeTargetConfiguration,
  setKind,
  setOverrideSampling,
  setProtocol,
  setRunMenuOpen,
  setSampler,
  setSamplingProfile,
  setScheduler,
  setSensitiveOptIn,
  setSidebarOpen,
  setSidebarTab,
  setSize,
  setSteps,
  setStrictAttribution,
  setSuiteSeedBatches,
  setSweepBatches,
  setSweepEnd,
  setSweepLoraId,
  setSweepMode,
  setSweepPrompt,
  setSweepPromptMode,
  setSweepScenarioId,
  setSweepStart,
  setSweepStep,
  setTargetLoras,
  setTargetModel,
  setTemplateId,
  setTriggerStrength,
  setTriggerWord,
  t,
}: UseApplyRunSettingsInputs) {
  const useRunSettings = () => {
    if (!run || !options) return;
    const storedConfigurations =
      run.kind === "suite" ? runConfigurations(run) : [];
    if (
      !options.models.includes(run.base_model)
      || storedConfigurations.some(
        (configuration) => !options.models.includes(configuration.model),
      )
    ) {
      onNotify({
        tone: "error",
        title: t("One or more models are no longer installed."),
      });
      return;
    }
    const resolveLoras = (
      selections: ComparisonRun["target_loras"],
    ): ComparisonLoraDraft[] | null => {
      const resolved = selections.map((selection) => ({
        selection,
        target: options.loras.find(
          (target) =>
            target.id === selection.id
            && target.evaluation.status !== "invalid",
        ),
      }));
      if (resolved.some(({ target }) => !target)) return null;
      return resolved.map(({ selection, target }) => ({
        id: selection.id,
        strength: selection.strengths?.[0]
          ?? target!.default_strength,
      }));
    };
    const resolvedBaseLoras = resolveLoras(run.base_loras);
    if (!resolvedBaseLoras) {
      onNotify({
        tone: "error",
        title: t("One or more LoRAs are no longer installed."),
      });
      return;
    }
    if (run.kind === "sweep") {
      const sweep = run.sweep;
      const target = sweep
        ? options.loras.find(
          (item) =>
            item.id === sweep.lora_id
            && item.evaluation.status !== "invalid",
        )
        : null;
      if (!sweep || !target) {
        onNotify({
          tone: "error",
          title: t("One or more LoRAs are no longer installed."),
        });
        return;
      }
      setKind("sweep");
      setStrictAttribution(false);
      setBaseLoras(resolvedBaseLoras);
      lastSweepTargetRef.current = target.id;
      lastPromptTargetRef.current = target.id;
      setSweepLoraId(target.id);
      setSweepBatches(sweep.seed_batches);
      const restoredTrigger = sweep.trigger_word
        && target.trigger_words.includes(sweep.trigger_word)
        ? sweep.trigger_word
        : (target.trigger_words[0] ?? "");
      setSweepMode(
        sweep.mode === "trigger-isolation" && restoredTrigger
          ? "trigger-isolation"
          : "strength",
      );
      setSweepStart(sweep.strength_start ?? target.recommended_min_strength);
      setSweepEnd(sweep.strength_end ?? target.recommended_max_strength);
      setSweepStep(sweep.strength_step ?? target.strength_step);
      setTriggerStrength(sweep.trigger_strength ?? target.default_strength);
      setTriggerWord(restoredTrigger);
      if (sweep.prompt_source === "scenario" && sweep.scenario_id) {
        setSweepPromptMode("builtin");
        setSweepScenarioId(sweep.scenario_id);
      } else {
        setSweepPromptMode("custom");
        setSweepPrompt(sweep.prompt ?? "");
      }
    } else {
      if (!storedConfigurations.length) {
        onNotify({
          tone: "error",
          title: t("One or more models are no longer installed."),
        });
        return;
      }
      const restoredConfigurations = storedConfigurations.map(
        (configuration) => ({
          configuration,
          loras: resolveLoras(configuration.loras),
        }),
      );
      if (
        restoredConfigurations.some(({ loras }) => !loras)
        || !run.template_id
        || !options.templates.some(
          (template) => template.id === run.template_id,
        )
      ) {
        onNotify({
          tone: "error",
          title: t("This comparison template is no longer available."),
        });
        return;
      }
      setKind("suite");
      setTemplateId(run.template_id);
      setStrictAttribution(Boolean(run.strict_attribution));
      const batches = Math.max(1, run.seed_batches ?? 1);
      setSuiteSeedBatches(
        maxSuiteSeedBatches === undefined
          ? batches
          : Math.min(maxSuiteSeedBatches, batches),
      );
      const [restoredBase, restoredTarget, ...restoredAdditional] =
        restoredConfigurations;
      setBaseModel(restoredBase!.configuration.model);
      setBaseLoras(restoredBase!.loras!);
      setIncludeTargetConfiguration(Boolean(restoredTarget));
      if (restoredTarget) {
        setTargetModel(restoredTarget.configuration.model);
        setTargetLoras(restoredTarget.loras!);
      }
      setAdditionalConfigurations(
        restoredAdditional.map(({ configuration, loras }, index) => ({
          key: `restored-${nextConfigurationKeyRef.current++}-${index}`,
          model: configuration.model,
          loras: loras!,
        })),
      );
    }
    if (run.kind === "sweep") setBaseModel(run.base_model);
    setProtocol(run.protocol);
    setSamplingProfile(run.sampling_profile);
    // A size the service no longer offers falls back to its default.
    setSize(run.width === run.height && options?.limits.sizes.includes(run.width) ? run.width : null);
    setSteps(run.steps);
    const firstCase = run.cases[0];
    if (run.sampling_profile === "canonical" && firstCase) {
      setSampler(firstCase.sampler);
      setScheduler(firstCase.scheduler);
      setOverrideSampling(true);
    } else {
      setOverrideSampling(false);
    }
    setSensitiveOptIn(run.include_sensitive);
    setRunMenuOpen(false);
    setSidebarTab("new");
    setSidebarOpen(true);
  };

  return {
    useRunSettings,
  };
}
