import type { Locale, Translate } from "../../../i18n";
import { SegmentedControl } from "../../../components/SegmentedControl";
import { Select } from "../../../components/Select";
import type {
  ComparisonLoraTarget,
  ComparisonOptions,
  ComparisonPrompt,
} from "../../../types/api";
import { categoryLabel, formatStrength, promptLabel, promptPeopleLabel, targetLabel } from "../domain";
import { ConfigurationEditor } from "./ConfigurationEditor";
import { Badge, Field } from "../../../components/ui";
import type { ComparisonPlanner } from "../hooks/useComparisonPlanner";

interface SweepPlannerProps {
  /** The comparison being planned. */
  planner: ComparisonPlanner;
  estimatedRenderCount: number;
  locale: Locale;
  options: ComparisonOptions | null;
  selectBaseModel: (value: string) => void;
  sweepPromptOptions: { scenario: ComparisonPrompt; recommendation: string; }[];
  sweepRequiredConcepts: string[];
  sweepScenario: ComparisonPrompt | null;
  sweepStrengths: number[];
  sweepTarget: ComparisonLoraTarget | null;
  t: Translate;
}

/** LoRA strength sweep and trigger-isolation planner. */
export function SweepPlanner({
  planner,
  estimatedRenderCount,
  locale,
  options,
  selectBaseModel,
  sweepPromptOptions,
  sweepRequiredConcepts,
  sweepScenario,
  sweepStrengths,
  sweepTarget,
  t,
}: SweepPlannerProps) {
  const {
    baseLoras,
    baseModel,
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
    sweepScenarioId,
    sweepStart,
    sweepStep,
    triggerStrength,
    triggerWord,
  } = planner;
  return (
    <>
      <section className="surface-card surface-card--compact grid gap-2 min-w-0 p-2 bg-surface-2 rounded-sm">
        <header className="flex items-center justify-between gap-[7px] min-w-0 text-muted text-2xs">
          <span className="flex items-center gap-1.5 min-w-0">
            <b className="grid flex-[0_0_20px] size-5 place-items-center text-accent bg-accent-soft border border-accent-line rounded-full font-mono text-2xs">1</b>
            <strong className="text-ink text-xs">{t("Build the fixed configuration")}</strong>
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
          maxLoras={options?.limits.max_lora_stack ?? 0}
          onModelChange={selectBaseModel}
          onLorasChange={setBaseLoras}
        />
        <Field
          id="comparison-sweep-lora"
          label={t("Swept LoRA")}
          hint={t(
            "This LoRA is rendered once while off, then at every strength in the schedule.",
          )}
          description={
            sweepTarget
              ? t(
                  "Published range {min}–{max}; recommended {recommendedMin}–{recommendedMax}",
                  {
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
                  },
                )
              : undefined
          }
          className="pt-0.5 border-t border-t-line"
        >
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
        </Field>
        <SegmentedControl
          ariaLabel={t("Sweep mode")}
          options={[
            { id: "strength", label: t("Strength range") },
            {
              id: "trigger-isolation",
              label: t("Trigger isolation"),
              disabled: !(sweepTarget?.trigger_words.length),
            },
          ]}
          value={sweepMode}
          onChange={setSweepMode}
        />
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
      <section className="surface-card surface-card--compact grid gap-2 min-w-0 p-2 bg-surface-2 rounded-sm">
        <header className="flex items-center justify-between gap-[7px] min-w-0 text-muted text-2xs">
          <span className="flex items-center gap-1.5 min-w-0">
            <b className="grid flex-[0_0_20px] size-5 place-items-center text-accent bg-accent-soft border border-accent-line rounded-full font-mono text-2xs">2</b>
            <strong className="text-ink text-xs">{t("Choose one prompt")}</strong>
          </span>
        </header>
        <SegmentedControl
          ariaLabel={t("Prompt source")}
          options={[
            { id: "builtin", label: t("Built-in prompt") },
            { id: "custom", label: t("Custom prompt") },
          ]}
          value={sweepPromptMode}
          onChange={(value) => {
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
        />
        {sweepPromptMode === "builtin" ? (
          <Field
            id="comparison-sweep-scenario"
            description={
              sweepScenario
                ? locale === "zh-CN"
                  ? sweepScenario.purpose_zh
                  : sweepScenario.purpose
                : undefined
            }
          >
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
            {sweepRequiredConcepts.length > 0 && (
              <div className="grid gap-0.5 min-w-0 py-1.5 px-[7px] text-muted bg-accent-soft border border-accent-line rounded-xs text-2xs leading-[1.35] wrap-anywhere">
                <strong className="text-ink-soft">{t("Required prompt concepts")}</strong>
                <span>{sweepRequiredConcepts.join(" · ")}</span>
              </div>
            )}
          </Field>
        ) : (
          <Field id="comparison-sweep-prompt" label={t("Custom prompt")}>
            <textarea className="w-full min-w-0 resize-y"
              id="comparison-sweep-prompt"
              rows={4}
              maxLength={2_000}
              value={sweepPrompt}
              onChange={(event) => setSweepPrompt(event.target.value)}
              placeholder={t("Describe the single scene to repeat at every strength.")}
            />
            {sweepRequiredConcepts.length > 0 && (
              <div className="grid gap-0.5 min-w-0 py-1.5 px-[7px] text-muted bg-accent-soft border border-accent-line rounded-xs text-2xs leading-[1.35] wrap-anywhere">
                <strong className="text-ink-soft">{t("Added to the effective prompt")}</strong>
                <span>{sweepRequiredConcepts.join(" · ")}</span>
              </div>
            )}
          </Field>
        )}
      </section>
      <section className="surface-card surface-card--compact grid gap-2 min-w-0 p-2 bg-surface-2 rounded-sm">
        <header className="flex items-center justify-between gap-[7px] min-w-0 text-muted text-2xs">
          <span className="flex items-center gap-1.5 min-w-0">
            <b className="grid flex-[0_0_20px] size-5 place-items-center text-accent bg-accent-soft border border-accent-line rounded-full font-mono text-2xs">3</b>
            <strong className="text-ink text-xs">
              {sweepMode === "strength"
                ? t("Set the strength schedule")
                : t("Set trigger isolation")}
            </strong>
          </span>
          <span>{t("{count} / {max} renders", {
            count: estimatedRenderCount,
            max: options?.limits.max_renders ?? 0,
          })}</span>
        </header>
        {sweepMode === "strength" ? (
          <>
            <div className="comparison-sweep-grid grid grid-cols-2 gap-1.5">
              {[
                ["start", t("Start"), sweepStart, setSweepStart],
                ["end", t("End"), sweepEnd, setSweepEnd],
                ["step", t("Step"), sweepStep, setSweepStep],
                ["batches", t("Seed batches"), sweepBatches, setSweepBatches],
              ].map(([id, label, value, setter]) => (
                <label className="grid gap-[3px] min-w-0 text-muted text-2xs" key={id as string}>
                  <span>{label as string}</span>
                  <input className="w-full min-w-0 min-h-[31px] py-[5px] px-[7px] text-center"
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
              className="comparison-sweep-schedule flex flex-wrap gap-1 min-w-0"
              aria-label={t("Strength schedule")}
            >
              {sweepStrengths.map((strength) => (
                <Badge
                  key={strength}
                  tone="neutral"
                  mono
                  className="py-[3px] px-1.5 bg-surface first:text-muted first:border-dashed"
                >
                  {strength === 0
                    ? t("Off · 0")
                    : formatStrength(strength, locale)}
                </Badge>
              ))}
            </div>
          </>
        ) : (
          <div className="grid gap-1.5">
            <label className="grid grid-cols-[minmax(0,1fr)_58px] items-center gap-2 min-w-0 text-muted text-2xs">
              <span>{t("Trigger strength")}</span>
              <input className="w-full min-w-0 text-center"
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
            <label className="grid grid-cols-[minmax(0,1fr)] items-center gap-2 min-w-0 text-muted text-2xs">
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
            <label className="grid grid-cols-[minmax(0,1fr)_58px] items-center gap-2 min-w-0 text-muted text-2xs">
              <span>{t("Seed batches")}</span>
              <input className="w-full min-w-0 text-center"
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
