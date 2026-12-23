import type { Locale, Translate } from "../../../i18n";
import type { Dispatch, SetStateAction } from "react";
import { CircleAlert, Copy, Minus, Plus } from "lucide-react";
import { Select } from "../../../components/Select";
import { Tooltip } from "../../../components/Tooltip";
import type { ComparisonOptions, ComparisonSuite, ComparisonTemplate } from "../../../types/api";
import { type AdditionalConfigurationDraft, type ComparisonLoraDraft, configurationBadge, protocolLabel, templateDescription } from "../domain";
import { ConfigurationEditor } from "./ConfigurationEditor";
import { HelpTip } from "./HelpTip";

interface SuitePlannerProps {
  addSuiteConfiguration: () => void;
  additionalConfigurations: AdditionalConfigurationDraft[];
  baseLoras: ComparisonLoraDraft[];
  baseModel: string;
  configurationsDiffer: boolean;
  copyBaseLoras: () => { id: string; strength: number; }[];
  estimatedRenderCount: number;
  includeTargetConfiguration: boolean;
  locale: Locale;
  maxConfigurations: number | undefined;
  maxSuiteSeedBatches: number | undefined;
  options: ComparisonOptions | null;
  protocol: ComparisonSuite;
  removeLastSuiteConfiguration: () => void;
  removeTargetConfiguration: () => void;
  selectBaseModel: (value: string) => void;
  selectedTemplate: ComparisonTemplate | null;
  setAdditionalConfigurations: Dispatch<SetStateAction<AdditionalConfigurationDraft[]>>;
  setBaseLoras: Dispatch<SetStateAction<ComparisonLoraDraft[]>>;
  setProtocol: Dispatch<SetStateAction<ComparisonSuite>>;
  setStrictAttribution: Dispatch<SetStateAction<boolean>>;
  setSuiteSeedBatches: Dispatch<SetStateAction<number>>;
  setTargetLoras: Dispatch<SetStateAction<ComparisonLoraDraft[]>>;
  setTargetModel: Dispatch<SetStateAction<string>>;
  setTemplateId: Dispatch<SetStateAction<string>>;
  size: 1024 | 2048;
  strictAttribution: boolean;
  suiteConfigurationCount: number;
  suiteSeedBatches: number;
  supportedProtocols: ComparisonSuite[];
  t: Translate;
  targetLoras: ComparisonLoraDraft[];
  targetModel: string;
  templateId: string;
  updateAdditionalConfiguration: (index: number, update: (configuration: AdditionalConfigurationDraft) => AdditionalConfigurationDraft) => void;
}

/** Template-matrix planner for one to N model and LoRA configurations. */
export function SuitePlanner({
  addSuiteConfiguration,
  additionalConfigurations,
  baseLoras,
  baseModel,
  configurationsDiffer,
  copyBaseLoras,
  estimatedRenderCount,
  includeTargetConfiguration,
  locale,
  maxConfigurations,
  maxSuiteSeedBatches,
  options,
  protocol,
  removeLastSuiteConfiguration,
  removeTargetConfiguration,
  selectBaseModel,
  selectedTemplate,
  setAdditionalConfigurations,
  setBaseLoras,
  setProtocol,
  setStrictAttribution,
  setSuiteSeedBatches,
  setTargetLoras,
  setTargetModel,
  setTemplateId,
  size,
  strictAttribution,
  suiteConfigurationCount,
  suiteSeedBatches,
  supportedProtocols,
  t,
  targetLoras,
  targetModel,
  templateId,
  updateAdditionalConfiguration,
}: SuitePlannerProps) {
  return (
    <>
      <section className="comparison-workflow-section">
        <header>
          <span>
            <b>1</b>
            <strong>{t("Choose a prompt template")}</strong>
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
          <div className="segmented comparison-planner__suite">
            {(options?.protocols ?? []).map(
              ({ id: value }) => (
                <button
                  type="button"
                  className={`segmented__option ${protocol === value ? "is-active" : ""}`}
                  aria-pressed={protocol === value}
                  disabled={!supportedProtocols.includes(value)}
                  onClick={() => setProtocol(value)}
                  key={value}
                >
                  {protocolLabel(value, options?.protocols ?? [], locale, t)}
                  <small>
                    {selectedTemplate?.budgets[value] ?? 0}
                  </small>
                </button>
              ),
            )}
          </div>
          <label className="comparison-seed-batches" htmlFor="comparison-suite-seed-batches">
            <span>
              <strong>{t("Seed batches")}</strong>
              <small>
                {t(
                  "Repeat every planned configuration group with another matched seed.",
                )}
              </small>
            </span>
            <input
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
      <section className="comparison-workflow-section">
        <header>
          <span>
            <b>2</b>
            <strong>{t("Build configurations")}</strong>
          </span>
          <span>{t("{count} / {max} renders", {
            count: estimatedRenderCount,
            max: options?.limits.max_renders ?? 0,
          })}</span>
        </header>
        <div className="comparison-configuration-count">
          <span>
            <strong>{t("Configuration count")}</strong>
            <small>
              {t(
                suiteConfigurationCount === 1
                  ? "Capability evaluation"
                  : "Configuration comparison",
              )}
            </small>
          </span>
          <div
            className="comparison-configuration-count__stepper"
            role="group"
            aria-label={t("Configuration count")}
          >
            <Tooltip
              label={t("Remove last configuration")}
              placement="top"
            >
              <button
                type="button"
                className="icon-button"
                aria-label={t("Remove last configuration")}
                disabled={suiteConfigurationCount <= 1}
                onClick={removeLastSuiteConfiguration}
              >
                <Minus size={15} aria-hidden="true" />
              </button>
            </Tooltip>
            <output aria-live="polite">
              {suiteConfigurationCount}
            </output>
            <Tooltip label={t("Add configuration")} placement="top">
              <button
                type="button"
                className="icon-button"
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
            <div className="comparison-config-divider">
              <span>{t("versus")}</span>
              <button
                type="button"
                className="button button--secondary button--small"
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
              className="comparison-additional-config"
              key={configuration.key}
            >
              <div className="comparison-config-divider">
                <span>{t("versus")}</span>
                <button
                  type="button"
                  className="button button--secondary button--small"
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
          <p className="comparison-inline-notice">
            <CircleAlert size={14} aria-hidden="true" />
            {t("Every configuration must use a unique model and LoRA stack.")}
          </p>
        )}
        {suiteConfigurationCount >= 2 && (
          <>
            <label className="comparison-strict-attribution">
              <input
                type="checkbox"
                checked={strictAttribution}
                onChange={(event) =>
                  setStrictAttribution(event.target.checked)
                }
              />
              <span>
                <strong>{t("Require one meaningful change")}</strong>
                <small>
                  {t(
                    "Require every alternative to differ from configuration A in exactly one meaningful way.",
                  )}
                </small>
              </span>
            </label>
            {strictAttribution && (
              <p className="comparison-attribution-warning" role="alert">
                <CircleAlert size={14} aria-hidden="true" />
                <span>
                  <strong>{t("Strict attribution is on")}</strong>
                  {t("Preview must find exactly one meaningful change.")}
                </span>
              </p>
            )}
          </>
        )}
      </section>
    </>
  );
}
