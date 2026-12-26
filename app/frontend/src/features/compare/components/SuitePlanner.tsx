import type { Locale, Translate } from "../../../i18n";
import { CircleAlert, Copy, Minus, Plus } from "lucide-react";
import { SegmentedControl } from "../../../components/SegmentedControl";
import { Select } from "../../../components/Select";
import { Tooltip } from "../../../components/Tooltip";
import { Notice } from "../../../components/ui";
import type { ComparisonOptions, ComparisonSuite, ComparisonTemplate } from "../../../types/api";
import { type AdditionalConfigurationDraft, configurationBadge, protocolLabel, templateDescription } from "../domain";
import { ConfigurationEditor } from "./ConfigurationEditor";
import { HelpTip } from "../../../components/ui";
import type { ComparisonPlanner } from "../hooks/useComparisonPlanner";

interface SuitePlannerProps {
  /** The comparison being planned. */
  planner: ComparisonPlanner;
  addSuiteConfiguration: () => void;
  configurationsDiffer: boolean;
  copyBaseLoras: () => { id: string; strength: number; }[];
  estimatedRenderCount: number;
  locale: Locale;
  maxConfigurations: number | undefined;
  maxSuiteSeedBatches: number | undefined;
  options: ComparisonOptions | null;
  removeLastSuiteConfiguration: () => void;
  removeTargetConfiguration: () => void;
  selectBaseModel: (value: string) => void;
  selectedTemplate: ComparisonTemplate | null;
  suiteConfigurationCount: number;
  supportedProtocols: ComparisonSuite[];
  t: Translate;
  updateAdditionalConfiguration: (index: number, update: (configuration: AdditionalConfigurationDraft) => AdditionalConfigurationDraft) => void;
}

/** Template-matrix planner for one to N model and LoRA configurations. */
export function SuitePlanner({
  planner,
  addSuiteConfiguration,
  configurationsDiffer,
  copyBaseLoras,
  estimatedRenderCount,
  locale,
  maxConfigurations,
  maxSuiteSeedBatches,
  options,
  removeLastSuiteConfiguration,
  removeTargetConfiguration,
  selectBaseModel,
  selectedTemplate,
  suiteConfigurationCount,
  supportedProtocols,
  t,
  updateAdditionalConfiguration,
}: SuitePlannerProps) {
  const {
    additionalConfigurations,
    baseLoras,
    baseModel,
    includeTargetConfiguration,
    protocol,
    setAdditionalConfigurations,
    setBaseLoras,
    setProtocol,
    setStrictAttribution,
    setSuiteSeedBatches,
    setTargetLoras,
    setTargetModel,
    setTemplateId,
    strictAttribution,
    suiteSeedBatches,
    targetLoras,
    targetModel,
    templateId,
  } = planner;
  return (
    <>
      <section className="surface-card surface-card--compact grid gap-2 min-w-0 p-2 bg-surface-2 rounded-sm">
        <header className="flex items-center justify-between gap-[7px] min-w-0 text-muted text-2xs">
          <span className="flex items-center gap-1.5 min-w-0">
            <b className="grid flex-[0_0_20px] size-5 place-items-center text-accent bg-accent-soft border border-accent-line rounded-full font-mono text-2xs">1</b>
            <strong className="text-ink text-xs">{t("Choose a prompt template")}</strong>
          </span>
          <HelpTip
            label={t(
              "A template is a reusable set of built-in prompts. All configurations receive the same prompt and seed.",
            )}
          />
        </header>
        <div className="field">
          <Select
            id="comparison-template"
            value={templateId}
            onChange={setTemplateId}
            compact
            options={(options?.templates ?? []).map((template) => ({
              value: template.id,
              label: locale === "zh-CN"
                ? template.native_label
                : template.label,
              hint: templateDescription(template, locale) || undefined,
            }))}
          />
          {selectedTemplate?.description && (
            <p className="field__hint">
              {templateDescription(selectedTemplate, locale)}
            </p>
          )}
        </div>
        <div className="field">
          <div className="field__label-row">
            <label>{t("Evaluation depth")}</label>
            <small>
              {selectedTemplate?.budgets[protocol] ?? 0}
              {" "}{t("prompts")}
            </small>
          </div>
          <SegmentedControl
            className="segmented--fill [&_.segmented__option]:gap-[5px]"
            ariaLabel={t("Evaluation depth")}
            options={(options?.protocols ?? []).map(({ id: value }) => ({
              id: value,
              disabled: !supportedProtocols.includes(value),
              label: (
                <>
                  {protocolLabel(value, options?.protocols ?? [], locale, t)}
                  <small className="u-mono-meta">
                    {selectedTemplate?.budgets[value] ?? 0}
                  </small>
                </>
              ),
            }))}
            value={protocol}
            onChange={setProtocol}
          />
          <label className="grid grid-cols-[minmax(0,1fr)_58px] items-center gap-2 min-w-0 text-muted text-2xs" htmlFor="comparison-suite-seed-batches">
            <span className="grid gap-px min-w-0">
              <strong className="text-ink-soft text-2xs">{t("Seed batches")}</strong>
              <small>
                {t(
                  "Repeat every planned configuration group with another matched seed.",
                )}
              </small>
            </span>
            <input className="w-full min-w-0 text-center"
              id="comparison-suite-seed-batches"
              type="number"
              min={1}
              max={maxSuiteSeedBatches}
              step={1}
              value={suiteSeedBatches}
              onChange={(event) => {
                const batches = Math.max(1, Number(event.target.value));
                setSuiteSeedBatches(
                  maxSuiteSeedBatches === undefined
                    ? batches
                    : Math.min(maxSuiteSeedBatches, batches),
                );
              }}
            />
          </label>
        </div>
      </section>
      <section className="surface-card surface-card--compact grid gap-2 min-w-0 p-2 bg-surface-2 rounded-sm">
        <header className="flex items-center justify-between gap-[7px] min-w-0 text-muted text-2xs">
          <span className="flex items-center gap-1.5 min-w-0">
            <b className="grid flex-[0_0_20px] size-5 place-items-center text-accent bg-accent-soft border border-accent-line rounded-full font-mono text-2xs">2</b>
            <strong className="text-ink text-xs">{t("Build configurations")}</strong>
          </span>
          <span>{t("{count} / {max} renders", {
            count: estimatedRenderCount,
            max: options?.limits.max_renders ?? 0,
          })}</span>
        </header>
        <div className="surface-card surface-card--compact surface-row surface-row--between comparison-configuration-count flex-row gap-2.5 pt-1.5 pr-[7px] pb-1.5 pl-[9px] rounded-xs">
          <span className="grid gap-px min-w-0">
            <strong className="text-ink text-2xs">{t("Configuration count")}</strong>
            <small className="text-muted text-2xs">
              {t(
                suiteConfigurationCount === 1
                  ? "Capability evaluation"
                  : "Configuration comparison",
              )}
            </small>
          </span>
          <div
            className="flex items-center gap-[3px]"
            role="group"
            aria-label={t("Configuration count")}
          >
            <Tooltip
              label={t("Remove last configuration")}
              placement="top"
            >
              <button
                type="button"
                className="icon-button icon-button--sm"
                aria-label={t("Remove last configuration")}
                disabled={suiteConfigurationCount <= 1}
                onClick={removeLastSuiteConfiguration}
              >
                <Minus size={15} aria-hidden="true" />
              </button>
            </Tooltip>
            <output className="min-w-[26px] text-accent font-mono text-xs font-semibold text-center" aria-live="polite">
              {suiteConfigurationCount}
            </output>
            <Tooltip label={t("Add configuration")} placement="top">
              <button
                type="button"
                className="icon-button icon-button--sm"
                aria-label={t("Add configuration")}
                disabled={
                  maxConfigurations === undefined || suiteConfigurationCount >= maxConfigurations
                }
                onClick={addSuiteConfiguration}
              >
                <Plus size={15} aria-hidden="true" />
              </button>
            </Tooltip>
          </div>
        </div>
        <ConfigurationEditor
          id="comparison-baseline"
          title={t(
            suiteConfigurationCount === 1
              ? "Capability configuration"
              : "Baseline configuration",
          )}
          badge="A"
          model={baseModel}
          models={options?.models ?? []}
          loras={baseLoras}
          availableLoras={options?.loras ?? []}
          maxLoras={options?.limits.max_lora_stack ?? 0}
          onModelChange={selectBaseModel}
          onLorasChange={setBaseLoras}
        />
        {includeTargetConfiguration && (
          <>
            <div className="u-eyebrow flex items-center justify-between gap-2 min-w-0 px-[3px]">
              <span>{t("versus")}</span>
              <button
                type="button"
                className="button button--secondary button--small normal-case"
                onClick={() => {
                  setTargetModel(baseModel);
                  setTargetLoras(copyBaseLoras());
                }}
              >
                <Copy size={13} aria-hidden="true" />
                {t("Copy baseline")}
              </button>
            </div>
            <ConfigurationEditor
              id="comparison-candidate"
              title={t("Candidate configuration")}
              badge="B"
              model={targetModel}
              models={options?.models ?? []}
              loras={targetLoras}
              availableLoras={options?.loras ?? []}
              maxLoras={options?.limits.max_lora_stack ?? 0}
              onModelChange={setTargetModel}
              onLorasChange={setTargetLoras}
              onRemove={removeTargetConfiguration}
            />
          </>
        )}
        {additionalConfigurations.map((configuration, index) => {
          const badge = configurationBadge(index + 2);
          return (
            <div
              className="grid gap-[7px] min-w-0"
              key={configuration.key}
            >
              <div className="u-eyebrow flex items-center justify-between gap-2 min-w-0 px-[3px]">
                <span>{t("versus")}</span>
                <button
                  type="button"
                  className="button button--secondary button--small normal-case"
                  onClick={() =>
                    updateAdditionalConfiguration(
                      index,
                      (current) => ({
                        ...current,
                        model: baseModel,
                        loras: copyBaseLoras(),
                      }),
                    )
                  }
                >
                  <Copy size={13} aria-hidden="true" />
                  {t("Copy baseline")}
                </button>
              </div>
              <ConfigurationEditor
                id={`comparison-configuration-${index + 3}`}
                title={t("Configuration {label}", { label: badge })}
                badge={badge}
                model={configuration.model}
                models={options?.models ?? []}
                loras={configuration.loras}
                availableLoras={options?.loras ?? []}
                maxLoras={options?.limits.max_lora_stack ?? 0}
                onModelChange={(model) =>
                  updateAdditionalConfiguration(
                    index,
                    (current) => ({ ...current, model }),
                  )
                }
                onLorasChange={(loras) =>
                  updateAdditionalConfiguration(
                    index,
                    (current) => ({ ...current, loras }),
                  )
                }
                onRemove={() =>
                  setAdditionalConfigurations((current) =>
                    current.filter(
                      (_, configurationIndex) =>
                        configurationIndex !== index,
                    )
                  )
                }
              />
            </div>
          );
        })}
        {!configurationsDiffer && (
          <Notice
            tone="danger"
            compact
            icon={<CircleAlert size={14} aria-hidden="true" />}
          >
            {t("Every configuration must use a unique model and LoRA stack.")}
          </Notice>
        )}
        {suiteConfigurationCount >= 2 && (
          <>
            <label className="comparison-strict-attribution grid grid-cols-[auto_minmax(0,1fr)] items-start gap-[7px] min-w-0 p-[7px] text-ink-soft bg-surface border border-line rounded-xs cursor-pointer">
              <input className="mt-0.5"
                type="checkbox"
                checked={strictAttribution}
                onChange={(event) =>
                  setStrictAttribution(event.target.checked)
                }
              />
              <span className="grid gap-0.5 min-w-0">
                <strong className="text-2xs">{t("Require one meaningful change")}</strong>
                <small className="text-muted text-2xs leading-[1.35]">
                  {t(
                    "Require every alternative to differ from configuration A in exactly one meaningful way.",
                  )}
                </small>
              </span>
            </label>
            {strictAttribution && (
              <Notice
                tone="danger"
                compact
                role="alert"
                icon={<CircleAlert size={14} aria-hidden="true" />}
                className="comparison-attribution-warning mt-1 mx-0 mb-0"
              >
                <span className="grid gap-0.5">
                  <strong>{t("Strict attribution is on")}</strong>
                  {t("Preview must find exactly one meaningful change.")}
                </span>
              </Notice>
            )}
          </>
        )}
      </section>
    </>
  );
}
