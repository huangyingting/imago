import type { Locale, Translate } from "../../../i18n";
import type { Dispatch, SetStateAction } from "react";
import { Settings2 } from "lucide-react";
import { Select } from "../../../components/Select";
import type { ComparisonOptions, ComparisonSamplingProfile, Sampler, Scheduler } from "../../../types/api";
import type { ComparisonPlannerMode } from "../domain";
import { HelpTip } from "./HelpTip";

interface ComparisonAdvancedSettingsProps {
  /** The comparison's base model, whose sampling choices apply. */
  baseModel: string;
  kind: ComparisonPlannerMode;
  locale: Locale;
  options: ComparisonOptions | null;
  overrideSampling: boolean;
  sampler: string;
  samplingProfile: ComparisonSamplingProfile;
  scheduler: string;
  setOverrideSampling: Dispatch<SetStateAction<boolean>>;
  setSampler: Dispatch<SetStateAction<string>>;
  setSamplingProfile: Dispatch<SetStateAction<ComparisonSamplingProfile>>;
  setScheduler: Dispatch<SetStateAction<string>>;
  setSize: Dispatch<SetStateAction<number | null>>;
  setSteps: Dispatch<SetStateAction<number>>;
  size: number;
  steps: number;
  t: Translate;
}

/** Sampling profile, render size, and step overrides for a comparison. */
export function ComparisonAdvancedSettings({
  baseModel,
  kind,
  locale,
  options,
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
  t,
}: ComparisonAdvancedSettingsProps) {
  const modelSampling = options?.model_sampling[baseModel];
  const presets = modelSampling?.presets ?? [];
  return (
    <details className="comparison-advanced">
      <summary>
        <Settings2 size={15} aria-hidden="true" />
        {t("Evaluation settings")}
      </summary>
      <div className="comparison-advanced__body">
        {kind === "suite" && (
          <div className="field">
            <div className="field__label-row">
              <label htmlFor="comparison-sampling">{t("Sampling coverage")}</label>
              <HelpTip
                label={t(
                  "Canonical renders each model at its own preset. Robustness rotates the base model's benchmarked sampler and scheduler pairs.",
                )}
              />
            </div>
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
          </div>
        )}
        {samplingProfile === "canonical" && (
          <div className="comparison-switch-with-help">
            <label className="field__switch">
              <input
                type="checkbox"
                checked={overrideSampling}
                onChange={(event) => {
                  const checked = event.target.checked;
                  setOverrideSampling(checked);
                  // Start from what the base model renders with.
                  if (checked && modelSampling) {
                    setSampler(modelSampling.default.sampler);
                    setScheduler(modelSampling.default.scheduler);
                    setSteps(modelSampling.default.steps);
                  }
                }}
              />
              <span>{t("Override profile sampling")}</span>
            </label>
            <HelpTip
              label={t(
                "Use custom sampler, scheduler, and steps instead of each model's preset.",
              )}
            />
          </div>
        )}
        {samplingProfile === "canonical" && overrideSampling && (
          <>
            {presets.length > 0 && <div className="field">
              <div className="field__label-row">
                <label htmlFor="comparison-sampling-preset">
                  {t("Tested combination")}
                </label>
                <HelpTip
                  label={t(
                    "Choose a combination benchmarked on this model, or set each value yourself.",
                  )}
                />
              </div>
              <Select
                id="comparison-sampling-preset"
                value={
                  presets.find(
                    (preset) =>
                      preset.sampler === sampler
                      && preset.scheduler === scheduler
                      && preset.size === size,
                  )?.id ?? "custom"
                }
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
              {(() => {
                const preset = presets.find(
                  (candidate) =>
                    candidate.sampler === sampler
                    && candidate.scheduler === scheduler
                    && candidate.size === size,
                );
                return preset ? (
                  <small className="field__hint">
                    {locale === "zh-CN"
                      ? preset.native_description
                      : preset.description}
                  </small>
                ) : null;
              })()}
            </div>}
            <div className="comparison-advanced__pair">
              <div className="field">
                <div className="field__label-row">
                  <label htmlFor="comparison-sampler">{t("Sampler")}</label>
                  <HelpTip
                    label={t("Sampler controls the denoising algorithm.")}
                  />
                </div>
                <Select
                  id="comparison-sampler"
                  value={sampler}
                  compact
                  onChange={(value) => setSampler(value as Sampler)}
                  options={(modelSampling?.samplers ?? [sampler])
                    .map((value) => ({ value, label: value }))}
                />
              </div>
              <div className="field">
                <div className="field__label-row">
                  <label htmlFor="comparison-scheduler">{t("Scheduler")}</label>
                  <HelpTip
                    label={t("Scheduler controls how noise changes across steps.")}
                  />
                </div>
                <Select
                  id="comparison-scheduler"
                  value={scheduler}
                  compact
                  onChange={(value) => setScheduler(value as Scheduler)}
                  options={(modelSampling?.schedulers ?? [scheduler])
                    .map((value) => ({ value, label: value }))}
                />
              </div>
            </div>
            <div className="field">
              <div className="field__label-row">
                <label htmlFor="comparison-steps">{t("Steps")}</label>
                <HelpTip
                  label={t("More steps can refine detail but take longer.")}
                />
              </div>
              <input
                id="comparison-steps"
                type="number"
                min={1}
                max={options?.limits.max_steps}
                value={steps}
                onChange={(event) => setSteps(Number(event.target.value))}
              />
            </div>
          </>
        )}
        <div className="field">
          <div className="field__label-row">
            <label>{t("Image size")}</label>
            <HelpTip
              label={t("Every image in the comparison uses this size.")}
            />
          </div>
          <div className="segmented">
            {(options?.limits.sizes ?? []).map((value) => (
              <button
                type="button"
                className={`segmented__option ${size === value ? "is-active" : ""}`}
                aria-pressed={size === value}
                onClick={() => setSize(value)}
                key={value}
              >
                {value}
              </button>
            ))}
          </div>
        </div>
      </div>
    </details>
  );
}
