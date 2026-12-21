import type { Locale, Translate } from "../../../i18n";
import type { Dispatch, SetStateAction } from "react";
import { Select } from "../../../components/Select";
import type {
  ComparisonLoraTarget,
  ComparisonOptions,
  ComparisonPrompt,
  ComparisonSweepMode,
} from "../../../types/api";
import { type ComparisonLoraDraft, categoryLabel, formatStrength, promptLabel, promptPeopleLabel, targetLabel } from "../domain";
import { ConfigurationEditor } from "./ConfigurationEditor";
import { HelpTip } from "./HelpTip";

interface SweepPlannerProps {
  baseLoras: ComparisonLoraDraft[];
  baseModel: string;
  estimatedRenderCount: number;
  locale: Locale;
  options: ComparisonOptions | null;
  selectBaseModel: (value: string) => void;
  setBaseLoras: Dispatch<SetStateAction<ComparisonLoraDraft[]>>;
  setSweepBatches: Dispatch<SetStateAction<number>>;
  setSweepEnd: Dispatch<SetStateAction<number>>;
  setSweepLoraId: Dispatch<SetStateAction<string>>;
  setSweepMode: Dispatch<SetStateAction<ComparisonSweepMode>>;
  setSweepPrompt: Dispatch<SetStateAction<string>>;
  setSweepPromptMode: Dispatch<SetStateAction<"builtin" | "custom">>;
  setSweepScenarioId: Dispatch<SetStateAction<string>>;
  setSweepStart: Dispatch<SetStateAction<number>>;
  setSweepStep: Dispatch<SetStateAction<number>>;
  setTriggerStrength: Dispatch<SetStateAction<number>>;
  setTriggerWord: Dispatch<SetStateAction<string>>;
  sweepBatches: number;
  sweepEnd: number;
  sweepLoraId: string;
  sweepMode: ComparisonSweepMode;
  sweepPrompt: string;
  sweepPromptMode: "builtin" | "custom";
  sweepPromptOptions: { scenario: ComparisonPrompt; recommendation: string; }[];
  sweepRequiredConcepts: string[];
  sweepScenario: ComparisonPrompt | null;
  sweepScenarioId: string;
  sweepStart: number;
  sweepStep: number;
  sweepStrengths: number[];
  sweepTarget: ComparisonLoraTarget | null;
  t: Translate;
  triggerStrength: number;
  triggerWord: string;
}

/** LoRA strength sweep and trigger-isolation planner. */
export function SweepPlanner({
  baseLoras,
  baseModel,
  estimatedRenderCount,
  locale,
  options,
  selectBaseModel,
  setBaseLoras,
  setSweepBatches,
  setSweepEnd,
  setSweepLoraId,
  setSweepMode,
  setSweepPrompt,
  setSweepPromptMode,
  setSweepScenarioId,
  setSweepStart,
  setSweepStep,
  setTriggerStrength,
  setTriggerWord,
  sweepBatches,
  sweepEnd,
  sweepLoraId,
  sweepMode,
  sweepPrompt,
  sweepPromptMode,
  sweepPromptOptions,
  sweepRequiredConcepts,
  sweepScenario,
  sweepScenarioId,
  sweepStart,
  sweepStep,
  sweepStrengths,
  sweepTarget,
  t,
  triggerStrength,
  triggerWord,
}: SweepPlannerProps) {
  return (
    <>
      <section className="comparison-workflow-section">
        <header>
          <span>
            <b>1</b>
            <strong>{t("Build the fixed configuration")}</strong>
          </span>
        </header>
        <ConfigurationEditor
          id="comparison-sweep-base"
          title={t("Base configuration")}
          badge="A"
          model={baseModel}
          models={options?.models ?? []}
          loras={baseLoras}
          availableLoras={
            (options?.loras ?? []).filter(
              (target) => target.id !== sweepLoraId,
            )
          }
          maxLoras={options?.limits.max_lora_stack ?? 4}
          onModelChange={selectBaseModel}
          onLorasChange={setBaseLoras}
        />
        <div className="field comparison-sweep-target">
          <div className="field__label-row">
            <label htmlFor="comparison-sweep-lora">
              {t("Swept LoRA")}
            </label>
            <HelpTip
              label={t(
                "This LoRA is rendered once while off, then at every strength in the schedule.",
              )}
            />
          </div>
          <Select
            id="comparison-sweep-lora"
            value={sweepLoraId}
            onChange={setSweepLoraId}
            compact
            options={(options?.loras ?? [])
              .filter(
                (target) =>
                  target.evaluation.status !== "invalid"
                  && !baseLoras.some(
                    (selection) => selection.id === target.id,
                  ),
              )
              .map((target) => ({
                value: target.id,
                label: targetLabel(target, locale),
                hint: categoryLabel(target.category, t),
              }))}
          />
          {sweepTarget && (
            <p className="field__hint">
              {t("Published range {min}–{max}; recommended {recommendedMin}–{recommendedMax}", {
                min: formatStrength(sweepTarget.min_strength, locale),
                max: formatStrength(sweepTarget.max_strength, locale),
                recommendedMin: formatStrength(
                  sweepTarget.recommended_min_strength,
                  locale,
                ),
                recommendedMax: formatStrength(
                  sweepTarget.recommended_max_strength,
                  locale,
                ),
              })}
            </p>
          )}
        </div>
        <div
          className="segmented"
          role="group"
          aria-label={t("Sweep mode")}
        >
          {(["strength", "trigger-isolation"] as ComparisonSweepMode[]).map(
            (value) => (
              <button
                type="button"
                className={`segmented__option ${
                  sweepMode === value ? "is-active" : ""
                }`}
                aria-pressed={sweepMode === value}
                disabled={
                  value === "trigger-isolation"
                  && !(sweepTarget?.trigger_words.length)
                }
                onClick={() => setSweepMode(value)}
                key={value}
              >
                {value === "strength"
                  ? t("Strength range")
                  : t("Trigger isolation")}
              </button>
            ),
          )}
        </div>
        {sweepMode === "trigger-isolation" && (
          <p className="field__hint">
            {t("Compare LoRA off, LoRA on without its trigger, and LoRA on with its trigger.")}
          </p>
        )}
        {sweepTarget && sweepTarget.trigger_words.length === 0 && (
          <p className="field__hint">
            {t("Trigger isolation needs a published trigger word.")}
          </p>
        )}
      </section>
      <section className="comparison-workflow-section">
        <header>
          <span>
            <b>2</b>
            <strong>{t("Choose one prompt")}</strong>
          </span>
        </header>
        <div
          className="segmented"
          role="group"
          aria-label={t("Prompt source")}
        >
          {(["builtin", "custom"] as const).map((value) => (
            <button
              type="button"
              className={`segmented__option ${sweepPromptMode === value ? "is-active" : ""}`}
              aria-pressed={sweepPromptMode === value}
              onClick={() => {
                setSweepPromptMode(value);
                if (value === "builtin") {
                  const recommended = sweepPromptOptions.find(
                    (item) => item.recommendation === "recommended",
                  ) ?? sweepPromptOptions.find(
                    (item) => item.recommendation === "compatible",
                  );
                  if (recommended) {
                    setSweepScenarioId(recommended.scenario.id);
                  }
                }
              }}
              key={value}
            >
              {value === "builtin"
                ? t("Built-in prompt")
                : t("Custom prompt")}
            </button>
          ))}
        </div>
        {sweepPromptMode === "builtin" ? (
          <div className="field">
            <Select
              id="comparison-sweep-scenario"
              value={sweepScenarioId}
              onChange={setSweepScenarioId}
              compact
              options={sweepPromptOptions.map((item) => ({
                value: item.scenario.id,
                label: promptLabel(item.scenario, locale),
                hint: `${
                  item.recommendation === "recommended"
                    ? t("Recommended")
                    : item.recommendation === "compatible"
                      ? t("Compatible")
                      : t("Other")
                } · ${promptPeopleLabel(item.scenario.people, t)} · ${
                  item.scenario.sensitive
                    ? t("Adult")
                    : item.scenario.language.toUpperCase()
                }`,
              }))}
            />
            {sweepScenario && (
              <p className="field__hint">
                {locale === "zh-CN"
                  ? sweepScenario.purpose_zh
                  : sweepScenario.purpose}
              </p>
            )}
            {sweepRequiredConcepts.length > 0 && (
              <div className="comparison-required-concepts">
                <strong>{t("Required prompt concepts")}</strong>
                <span>{sweepRequiredConcepts.join(" · ")}</span>
              </div>
            )}
          </div>
        ) : (
          <div className="field">
            <label htmlFor="comparison-sweep-prompt">
              {t("Custom prompt")}
            </label>
            <textarea
              id="comparison-sweep-prompt"
              rows={4}
              maxLength={2_000}
              value={sweepPrompt}
              onChange={(event) => setSweepPrompt(event.target.value)}
              placeholder={t("Describe the single scene to repeat at every strength.")}
            />
            {sweepRequiredConcepts.length > 0 && (
              <div className="comparison-required-concepts">
                <strong>{t("Added to the effective prompt")}</strong>
                <span>{sweepRequiredConcepts.join(" · ")}</span>
              </div>
            )}
          </div>
        )}
      </section>
      <section className="comparison-workflow-section">
        <header>
          <span>
            <b>3</b>
            <strong>
              {sweepMode === "strength"
                ? t("Set the strength schedule")
                : t("Set trigger isolation")}
            </strong>
          </span>
          <span>{t("{count} / {max} renders", {
            count: estimatedRenderCount,
            max: options?.limits.max_renders ?? 64,
          })}</span>
        </header>
        {sweepMode === "strength" ? (
          <>
            <div className="comparison-sweep-grid">
              {[
                ["start", t("Start"), sweepStart, setSweepStart],
                ["end", t("End"), sweepEnd, setSweepEnd],
                ["step", t("Step"), sweepStep, setSweepStep],
                ["batches", t("Seed batches"), sweepBatches, setSweepBatches],
              ].map(([id, label, value, setter]) => (
                <label key={id as string}>
                  <span>{label as string}</span>
                  <input
                    type="number"
                    min={id === "batches" ? 1 : undefined}
                    max={
                      id === "batches"
                        ? options?.limits.max_sweep_batches
                        : undefined
                    }
                    step={id === "batches" ? 1 : "any"}
                    value={value as number}
                    onChange={(event) =>
                      (setter as (value: number) => void)(
                        Number(event.target.value),
                      )
                    }
                  />
                </label>
              ))}
            </div>
            <div
              className="comparison-sweep-schedule"
              aria-label={t("Strength schedule")}
            >
              {sweepStrengths.map((strength) => (
                <span key={strength}>
                  {strength === 0
                    ? t("Off · 0")
                    : formatStrength(strength, locale)}
                </span>
              ))}
            </div>
          </>
        ) : (
          <div className="comparison-trigger-grid">
            <label>
              <span>{t("Trigger strength")}</span>
              <input
                type="number"
                min={sweepTarget?.min_strength}
                max={sweepTarget?.max_strength}
                step={sweepTarget?.strength_step ?? "any"}
                value={triggerStrength}
                onChange={(event) =>
                  setTriggerStrength(Number(event.target.value))
                }
              />
            </label>
            <label>
              <span>{t("Trigger word")}</span>
              <Select
                id="comparison-trigger-word"
                value={triggerWord}
                onChange={setTriggerWord}
                compact
                disabled={!sweepTarget?.trigger_words.length}
                options={(sweepTarget?.trigger_words ?? []).map((word) => ({
                  value: word,
                  label: word,
                }))}
              />
            </label>
            <label>
              <span>{t("Seed batches")}</span>
              <input
                type="number"
                min={1}
                max={options?.limits.max_sweep_batches}
                step={1}
                value={sweepBatches}
                onChange={(event) => setSweepBatches(Number(event.target.value))}
              />
            </label>
          </div>
        )}
        <p className="field__hint">
          {t(
            sweepMode === "strength"
              ? "Each seed batch repeats the full schedule with one matched seed."
              : "Each seed batch repeats all three trigger-isolation variants with one matched seed.",
          )}
        </p>
      </section>
    </>
  );
}
