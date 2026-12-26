import type { Locale, Translate } from "../../../i18n";
import { Settings2 } from "lucide-react";
import { SegmentedControl } from "../../../components/SegmentedControl";
import { Select } from "../../../components/Select";
import type { ComparisonOptions, ComparisonSamplingProfile, Sampler, Scheduler } from "../../../types/api";
import { Field, HelpTip, Switch } from "../../../components/ui";
import type { ComparisonPlanner } from "../hooks/useComparisonPlanner";

interface ComparisonAdvancedSettingsProps {
  /** The comparison being planned. */
  planner: ComparisonPlanner;
  /** The comparison's base model, whose sampling choices apply. */
  locale: Locale;
  options: ComparisonOptions | null;
  t: Translate;
}

/** Sampling profile, render size, and step overrides for a comparison. */
export function ComparisonAdvancedSettings({
  planner,
  locale,
  options,
  t,
}: ComparisonAdvancedSettingsProps) {
  const {
    baseModel,
    kind,
    overrideSampling,
    sampler,
    samplingProfile,
    scheduler,
    setOverrideSampling,
    setSampler,
    setSamplingProfile,
    setScheduler,
    setSize,
    setSteps,
    size,
    steps,
  } = planner;
  const modelSampling = options?.model_sampling[baseModel];
  const presets = modelSampling?.presets ?? [];
  const activePreset = presets.find(
    (candidate) =>
      candidate.sampler === sampler
      && candidate.scheduler === scheduler
      && candidate.size === size,
  );
  return (
    <details className="comparison-advanced border-t border-t-line">
      <summary className="flex items-center font-semibold text-ink-soft cursor-pointer list-none gap-[7px] pt-2 text-xs">
        <Settings2 size={15} aria-hidden="true" />
        {t("Evaluation settings")}
      </summary>
      <div className="grid gap-2 pt-2">
        {kind === "suite" && (
          <Field
            id="comparison-sampling"
            label={t("Sampling coverage")}
            hint={t(
              "Canonical renders each model at its own preset. Robustness rotates the base model's benchmarked sampler and scheduler pairs.",
            )}
          >
            <Select
              id="comparison-sampling"
              value={samplingProfile}
              compact
              onChange={(value) => {
                const next = value as ComparisonSamplingProfile;
                setSamplingProfile(next);
                if (next === "robustness") {
                  setOverrideSampling(false);
                }
              }}
              options={[
                { value: "canonical", label: t("Canonical profile") },
                ...(modelSampling?.robustness === false
                  ? []
                  : [{ value: "robustness", label: t("Sampling robustness") }]),
              ]}
            />
          </Field>
        )}
        {samplingProfile === "canonical" && (
          <div className="grid grid-cols-[minmax(0,1fr)_auto] items-center gap-[5px]">
            <Switch
              className="min-h-8 py-[5px] px-[7px]"
              checked={overrideSampling}
              onChange={(checked) => {
                setOverrideSampling(checked);
                // Start from what the base model renders with.
                if (checked && modelSampling) {
                  setSampler(modelSampling.default.sampler);
                  setScheduler(modelSampling.default.scheduler);
                  setSteps(modelSampling.default.steps);
                }
              }}
              label={t("Override profile sampling")}
            />
            <HelpTip
              label={t(
                "Use custom sampler, scheduler, and steps instead of each model's preset.",
              )}
              placement="right"
            />
          </div>
        )}
        {samplingProfile === "canonical" && overrideSampling && (
          <>
            {presets.length > 0 && (
              <Field
                id="comparison-sampling-preset"
                label={t("Tested combination")}
                hint={t(
                  "Choose a combination benchmarked on this model, or set each value yourself.",
                )}
                description={
                  activePreset
                    ? locale === "zh-CN"
                      ? activePreset.native_description
                      : activePreset.description
                    : undefined
                }
              >
                <Select
                  id="comparison-sampling-preset"
                  value={activePreset?.id ?? "custom"}
                  compact
                  onChange={(value) => {
                    const preset = presets.find(
                      (candidate) => candidate.id === value,
                    );
                    if (!preset) return;
                    setSampler(preset.sampler);
                    setScheduler(preset.scheduler);
                    setSize(preset.size);
                  }}
                  options={[
                    { value: "custom", label: t("Set manually") },
                    ...presets.map((preset) => ({
                      value: preset.id,
                      label: locale === "zh-CN"
                        ? preset.native_label
                        : preset.label,
                    })),
                  ]}
                />
              </Field>
            )}
            <div className="grid grid-cols-[minmax(0,1fr)_minmax(0,1fr)] gap-[7px] max-mobile:grid-cols-1">
              <Field
                id="comparison-sampler"
                label={t("Sampler")}
                hint={t("Sampler controls the denoising algorithm.")}
              >
                <Select
                  id="comparison-sampler"
                  value={sampler}
                  compact
                  onChange={(value) => setSampler(value as Sampler)}
                  options={(modelSampling?.samplers ?? [sampler])
                    .map((value) => ({ value, label: value }))}
                />
              </Field>
              <Field
                id="comparison-scheduler"
                label={t("Scheduler")}
                hint={t("Scheduler controls how noise changes across steps.")}
              >
                <Select
                  id="comparison-scheduler"
                  value={scheduler}
                  compact
                  onChange={(value) => setScheduler(value as Scheduler)}
                  options={(modelSampling?.schedulers ?? [scheduler])
                    .map((value) => ({ value, label: value }))}
                />
              </Field>
            </div>
            <Field
              id="comparison-steps"
              label={t("Steps")}
              hint={t("More steps can refine detail but take longer.")}
            >
              <input
                id="comparison-steps"
                type="number"
                min={1}
                max={options?.limits.max_steps}
                value={steps}
                onChange={(event) => setSteps(Number(event.target.value))}
              />
            </Field>
          </>
        )}
        <Field
          id="comparison-size"
          label={t("Image size")}
          hint={t("Every image in the comparison uses this size.")}
          groupLabel
        >
          <SegmentedControl
            ariaLabel={t("Image size")}
            options={(options?.limits.sizes ?? []).map((value) => ({ id: value, label: value }))}
            value={size}
            onChange={setSize}
          />
        </Field>
      </div>
    </details>
  );
}
