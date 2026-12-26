import type { Locale, Translate } from "../../../i18n";
import { CircleAlert, LoaderCircle } from "lucide-react";
import { Notice } from "../../../components/ui";
import type { ComparisonLoraTarget, ComparisonOptions, ComparisonPlan } from "../../../types/api";
import { type ComparisonLoraDraft, checkLabel, comparisonWarningMessage, configurationBadge, coverageAxisLabel, differenceVariableLabel, formatStrength, localizedPurpose, promptLabel, protocolLabel, targetLabel, visibleComparisonWarnings } from "../domain";
import type { ComparisonPlanner } from "../hooks/useComparisonPlanner";

interface ComparisonPreviewPanelProps {
  /** The comparison being planned. */
  planner: ComparisonPlanner;
  additionalConfigurationTargets: ComparisonLoraTarget[][];
  locale: Locale;
  /** The evaluation protocols the service publishes. */
  protocols: ComparisonOptions["protocols"];
  preview: ComparisonPlan | null;
  previewError: string | null;
  previewing: boolean;
  selectedBaseTargets: ComparisonLoraTarget[];
  selectedTargetConfigurationTargets: ComparisonLoraTarget[];
  stackStrengthsValid: (selections: ComparisonLoraDraft[], targets: ComparisonLoraTarget[]) => boolean;
  t: Translate;
}

/** Resolved plan preview: coverage, differences, warnings, and render budget. */
export function ComparisonPreviewPanel({
  planner,
  additionalConfigurationTargets,
  locale,
  protocols,
  preview,
  previewError,
  previewing,
  selectedBaseTargets,
  selectedTargetConfigurationTargets,
  stackStrengthsValid,
  t,
}: ComparisonPreviewPanelProps) {
  const {
    additionalConfigurations,
    baseLoras,
    includeTargetConfiguration,
    kind,
    targetLoras,
  } = planner;
  return (
    <>
      {(previewing || preview || previewError) && (
        <div
          className="surface-card surface-card--compact surface-card--flat comparison-profile"
          data-status={
            !stackStrengthsValid(baseLoras, selectedBaseTargets)
            || (
              kind === "suite"
              && (
                (
                  includeTargetConfiguration
                  && !stackStrengthsValid(
                    targetLoras,
                    selectedTargetConfigurationTargets,
                  )
                )
                || additionalConfigurations.some(
                  (configuration, index) =>
                    !stackStrengthsValid(
                      configuration.loras,
                      additionalConfigurationTargets[index] ?? [],
                    ),
                )
              )
            )
              ? "invalid"
              : undefined
          }
        >
          {previewing ? (
            <span>
              <LoaderCircle className="spin" size={14} aria-hidden="true" />
              {t("Building evaluation plan…")}
            </span>
          ) : preview ? (
            <>
              <strong>
                {locale === "zh-CN"
                  ? preview.profile?.native_label
                  : preview.profile?.label}
              </strong>
              <span>
                {preview.cases.length} {t("scenarios")}
                {" · "}
                {preview.render_count} {t("renders")}
                {" · "}
                {((preview.pixel_count ?? 0) / 1_000_000).toFixed(1)} MP
              </span>
              <small className="u-mono-meta">
                {t("Coverage")}: {
                  Object.entries(preview.coverage?.axes ?? {})
                    .filter(([, values]) => values.length > 1)
                    .map(
                      ([axis, values]) =>
                        `${coverageAxisLabel(axis, locale)} ${values.length}`,
                    )
                    .join(" · ")
                }
              </small>
              {(
                preview.differences?.length
                  ? preview.differences
                  : preview.difference
                    ? [preview.difference]
                    : []
              ).filter(
                (difference) => difference.status === "multiple",
              ).map((difference, index) => (
                <Notice
                  tone="danger"
                  compact
                  role="alert"
                  icon={<CircleAlert size={14} aria-hidden="true" />}
                  className="comparison-attribution-warning"
                  key={index}
                >
                  <span>
                    <strong>
                      {"configuration_label" in difference
                        ? `${difference.configuration_label}: `
                        : ""}
                      {t("Multiple variables changed")}
                    </strong>
                    {t("Results cannot be attributed to one change alone.")}{" "}
                    {difference.variables
                      .map((variable) =>
                        differenceVariableLabel(variable, t)
                      )
                      .join(" · ")}
                  </span>
                </Notice>
              ))}
              {visibleComparisonWarnings(
                preview.difference,
                preview.warnings,
              ).map((warning) => (
                <Notice
                  tone="neutral"
                  compact
                  icon={<CircleAlert size={13} aria-hidden="true" />}
                  className="comparison-plan-warning"
                  key={warning.code}
                >
                  <span>{comparisonWarningMessage(warning, t)}</span>
                </Notice>
              ))}
              <details className="comparison-profile__details">
                <summary>{t("Plan details")}</summary>
                <dl>
                  <div>
                    <dt>{t("Profile")}</dt>
                    <dd>
                      {protocolLabel(preview.protocol, protocols, locale, t)}
                    </dd>
                  </div>
                  {(
                    preview.configurations?.some(
                      (configuration) => configuration.loras.length > 0,
                    )
                    || preview.target_loras.length > 0
                  ) && (
                    <div>
                      <dt>{t("Strengths")}</dt>
                      <dd>
                        {(preview.configurations?.length
                          ? preview.configurations.flatMap(
                              (configuration, configurationIndex) =>
                                configuration.loras.map((target) => ({
                                  configurationIndex,
                                  target,
                                })),
                            )
                          : preview.target_loras.map((target) => ({
                              configurationIndex: 1,
                              target,
                            }))
                        ).map(({ configurationIndex, target }) => (
                          <span
                            key={`${configurationIndex}:${target.id}`}
                          >
                            {configurationBadge(configurationIndex)}
                            {" · "}
                            {targetLabel(target, locale)}{" "}
                            {(target.strengths ?? [])
                              .map((strength) =>
                                formatStrength(strength, locale)
                              )
                              .join(" / ")}
                          </span>
                        ))}
                      </dd>
                    </div>
                  )}
                  <div>
                    <dt>{t("Sampling")}</dt>
                    <dd>
                      {preview.sampling_profile === "canonical"
                        ? t("Canonical profile")
                        : t("Sampling robustness")}{" "}
                      · {preview.steps}{" "}
                      {t("steps")} · {preview.width} × {preview.height}
                    </dd>
                  </div>
                  <div>
                    <dt>{t("Fixed variables")}</dt>
                    <dd>
                      {t(
                        kind === "sweep"
                          ? "Prompt, seed, model, fixed LoRAs, size, steps, and sampling stay matched across strengths."
                          : "Prompt, seed, size, steps, and sampling stay matched within every configuration group.",
                      )}
                    </dd>
                  </div>
                </dl>
                <div className="comparison-profile__axes">
                  {Object.entries(preview.coverage?.axes ?? {}).map(
                    ([axis, values]) => (
                      <span key={axis}>
                        <b>{coverageAxisLabel(axis, locale)}</b>
                        {values.length} {locale === "zh-CN" ? "类" : "types"}
                      </span>
                    ),
                  )}
                </div>
                <div className="comparison-plan-cases">
                  <strong>{t("Planned cases")}</strong>
                  {preview.cases.map((item, index) => (
                    <details key={item.id}>
                      <summary>
                        <span className="u-truncate">
                          {String(index + 1).padStart(2, "0")} ·{" "}
                          {promptLabel(item.prompt, locale)}
                        </span>
                        <small>
                          {t("seed {seed}", { seed: String(item.seed) })}
                          {item.seed_batch ? ` · ${t("Batch {count}", {
                            count: item.seed_batch,
                          })}` : ""}
                        </small>
                      </summary>
                      <div>
                        <p>{localizedPurpose(item, locale)}</p>
                        {(item.checks ?? item.prompt.checks).length > 0 && (
                          <p>
                            <b>{t("Checks")}:</b>{" "}
                            {(item.checks ?? item.prompt.checks)
                              .map((check) => checkLabel(check, locale))
                              .join(" · ")}
                          </p>
                        )}
                        <p>
                          <b>{t("Sampling")}:</b>{" "}
                          {item.sampler}/{item.scheduler} · {preview.steps}{" "}
                          {t("steps")}
                        </p>
                        <p>
                          <b>{t("Variants")}:</b>{" "}
                          {item.variants.map((variant) => variant.label).join(" · ")}
                        </p>
                        {item.prompt.evaluation_concepts?.length ? (
                          <p>
                            <b>{t("Required prompt concepts")}:</b>{" "}
                            {item.prompt.evaluation_concepts.join(" · ")}
                          </p>
                        ) : null}
                        {item.variants.some((variant) => variant.effective_prompt) && (
                          <div className="comparison-plan-effective-prompts">
                            <b>{t("Effective prompt additions")}</b>
                            {item.variants.flatMap((variant) =>
                              variant.effective_prompt
                              && variant.effective_prompt !== item.prompt.prompt
                                ? [(
                                    <span key={variant.id}>
                                      <strong>{variant.label}:</strong>{" "}
                                      {variant.effective_prompt}
                                    </span>
                                  )]
                                : []
                            )}
                          </div>
                        )}
                      </div>
                    </details>
                  ))}
                </div>
              </details>
            </>
          ) : previewError ? (
            <>
              <strong>{t("Evaluation plan unavailable")}</strong>
              <small>{previewError}</small>
            </>
          ) : null}
        </div>
      )}
    </>
  );
}
