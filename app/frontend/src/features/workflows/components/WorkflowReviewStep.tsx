import {
  ArrowLeft,
  Play,
  RotateCcw,
} from "lucide-react";

import { editResolutionSelectOptions } from "../../../components/EditResolutionOptions";
import { Select } from "../../../components/Select";
import { Tooltip } from "../../../components/Tooltip";
import { Notice } from "../../../components/ui";
import { serviceLabel } from "../../../i18n";
import { stepPolicy } from "../../../lib/generation/capabilities";
import type { WorkflowSeedStrategy, WorkflowTemplate } from "../../../types/api";
import {
  modelDisplayName,
  referenceThumbnailUrl,
  shotLabel,
} from "../domain";
import { ShotAspectSelect } from "./ShotAspectSelect";
import type { WorkflowWizardState } from "./useWorkflowWizard";

/** Step 3: review the shots and settings, then launch the run. */
export function ReviewStep({ wizard, template: selectedTemplate }: { wizard: WorkflowWizardState; template: WorkflowTemplate }) {
  const {
    modelBackends,
    sizes,
    enhancementPresets,
    outputSide,
    toggleLabels,
    editResolution,
    locale,
    t,
    setStep,
    shots,
    setShots,
    runName,
    setRunName,
    selectedModel,
    setSelectedModel,
    run,
    updateRun,
    preview,
    previewLoading,
    previewError,
    submitting,
    submitError,
    selectedBackend,
    activeRefMode,
    handleLaunch,
    estimatedItems,
  } = wizard;
  // The selected model's published step range; a distilled model fixes it.
  const steps = stepPolicy(selectedBackend);
  return (
    <section className="grid grid-cols-[minmax(0,1fr)_330px] gap-4.5 items-start max-desktop:grid-cols-1">
      <div className="surface-stack gap-3.5">
        <div className="surface-row surface-row--between surface-row--wrap workflow-stage__head items-start gap-3">
          <div>
            <h2 className="m-0 text-lg text-ink">{t("Review shots & compiled prompts")}</h2>
            <p className="mt-1 mx-0 mb-0 text-sm text-muted">
              {selectedTemplate.execution_mode === "fanout"
                ? t(
                    "Toggle individual shots or customize any prompt before queuing.",
                  )
                : t(
                    "Each row below will be queued as a standard image job using the selected model.",
                  )}
            </p>
          </div>
          <button
            type="button"
            className="button button--secondary button--small"
            onClick={() => setStep(2)}
          >
            <ArrowLeft size={14} aria-hidden="true" />
            <span>{t("Edit inputs")}</span>
          </button>
        </div>

        {previewError && (
          <Notice tone="danger" compact role="alert">
            {previewError}
          </Notice>
        )}

        {selectedTemplate.execution_mode === "fanout" ? (
          <div className="surface-stack gap-2.5">
            {shots.length > 1 && (
              <div className="flex items-center justify-between gap-3 pt-1.5 px-0.5 pb-2.5 text-xs text-muted">
                <span>
                  {t("{enabled} of {total} shots enabled", {
                    enabled: shots.filter((shot) => shot.enabled).length,
                    total: shots.length,
                  })}
                </span>
                <div className="flex items-center gap-3">
                  <button
                    type="button"
                    className="text-button"
                    onClick={() =>
                      setShots((prev) =>
                        prev.map((shot) => ({ ...shot, enabled: true })),
                      )
                    }
                  >
                    {t("Select all")}
                  </button>
                  <button
                    type="button"
                    className="text-button"
                    onClick={() =>
                      setShots((prev) =>
                        prev.map((shot) => ({ ...shot, enabled: false })),
                      )
                    }
                  >
                    {t("Clear all")}
                  </button>
                </div>
              </div>
            )}
            {shots.map((shot, idx) => {
              const compiled = preview?.items.find(
                (item) => item.shot_id === shot.id,
              );
              const originalShot = selectedTemplate.shots.find(
                (item) => item.id === shot.id,
              );
              const promptModified =
                originalShot != null && shot.prompt !== originalShot.prompt;
              const dimsText = compiled?.use_source_size
                ? t("Source size")
                : compiled?.width && compiled?.height
                  ? `${compiled.width}×${compiled.height}`
                  : null;
              return (
                <div
                  key={shot.id}
                  className={`surface-card workflow-shot-row py-3 px-3.5 ${shot.enabled ? "" : "opacity-55"}`}
                >
                  <div className="surface-row surface-row--between workflow-shot-row__head">
                    <label className="inline-flex items-center gap-2 text-sm text-ink cursor-pointer">
                      <input
                        type="checkbox"
                        checked={shot.enabled}
                        onChange={(event) =>
                          setShots((prev) =>
                            prev.map((item, i) =>
                              i === idx
                                ? { ...item, enabled: event.target.checked }
                                : item,
                            ),
                          )
                        }
                      />
                      <strong>{shotLabel(shot, locale)}</strong>
                    </label>
                    <div className="surface-row surface-row--wrap surface-row--tight workflow-shot-row__controls">
                      <ShotAspectSelect
                        shot={shot}
                        disabled={!shot.enabled}
                        allowSourceSize={Boolean(activeRefMode?.source_canvas)}
                        onChange={(next) =>
                          setShots((prev) => prev.map((item, i) => (i === idx ? next : item)))
                        }
                      />
                      {promptModified && originalShot && (
                        <Tooltip label={t("Reset prompt to default")} placement="top">
                          <button
                            type="button"
                            className="icon-button"
                            aria-label={t("Reset prompt to default")}
                            onClick={() =>
                              setShots((prev) =>
                                prev.map((item, i) =>
                                  i === idx
                                    ? { ...item, prompt: originalShot.prompt }
                                    : item,
                                ),
                              )
                            }
                          >
                            <RotateCcw size={13} aria-hidden="true" />
                          </button>
                        </Tooltip>
                      )}
                      {dimsText && (
                        <span className="u-mono-meta workflow-shot-row__seed">
                          {dimsText}
                        </span>
                      )}
                      {compiled && (
                        <span className="u-mono-meta workflow-shot-row__seed">
                          {t("Seed")} {compiled.seed}
                        </span>
                      )}
                    </div>
                  </div>
                  <textarea
                    className="field-control text-sm"
                    rows={2}
                    disabled={!shot.enabled}
                    value={shot.prompt}
                    onChange={(event) =>
                      setShots((prev) =>
                        prev.map((item, i) =>
                          i === idx
                            ? { ...item, prompt: event.target.value }
                            : item,
                        ),
                      )
                    }
                  />
                  {shot.enabled && compiled && (
                    <p className="workflow-shot-row__compiled m-0 text-xs text-muted leading-[1.4]">
                      <span className="font-medium text-ink-soft">{t("Compiled:")}</span> {compiled.prompt}
                    </p>
                  )}
                </div>
              );
            })}
          </div>
        ) : (
          <div className="surface-stack gap-2.5">
            {previewLoading && !preview && (
              <p className="text-muted text-sm">{t("Building job preview…")}</p>
            )}
            {(preview?.items ?? []).map((item) => {
              const dimsText = item.use_source_size
                ? t("Source size")
                : item.width && item.height
                  ? `${item.width}×${item.height}`
                  : null;
              return (
                <div key={item.index} className="surface-card flex-row items-start gap-3 py-3 px-3.5">
                  {item.source_reference_id && (
                    <img
                      className="media-cover size-14 rounded-xs border border-line shrink-0"
                      src={referenceThumbnailUrl(item.source_reference_id)}
                      alt={item.label}
                    />
                  )}
                  <div className="flex-1 min-w-0">
                    <div className="surface-row surface-row--between workflow-preview-row__head">
                      <strong>
                        #{item.index + 1} · {item.label}
                      </strong>
                      <div className="surface-row surface-row--wrap surface-row--tight workflow-shot-row__controls">
                        {dimsText && (
                          <span className="u-mono-meta workflow-shot-row__seed">
                            {dimsText}
                          </span>
                        )}
                        <span className="u-mono-meta workflow-shot-row__seed">
                          {t("Seed")} {item.seed}
                        </span>
                      </div>
                    </div>
                    <p className="mt-1 mx-0 mb-0 text-sm text-ink-soft leading-[1.45]">
                      {item.prompt || t("(Automatic background removal)")}
                    </p>
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>

      <aside className="surface-card workflow-review__rail gap-3 p-4 sticky top-[calc(var(--topbar-h)_+_16px)] max-desktop:static">
        <h3 className="m-0 text-lg text-ink">{t("Run settings")}</h3>

        <label className="field gap-1 text-xs text-ink-soft">
          <span>{t("Run name")}</span>
          <input
            type="text"
            value={runName}
            onChange={(event) => setRunName(event.target.value)}
          />
        </label>

        <div className="field gap-1 text-xs text-ink-soft">
          <span>{t("Model")}</span>
          <Select
            compact
            ariaLabel={t("Model")}
            value={selectedModel}
            options={selectedTemplate.eligible_models.map((modelId) => ({
              value: modelId,
              label: modelDisplayName(modelId, modelBackends),
            }))}
            onChange={setSelectedModel}
          />
        </div>

        {activeRefMode &&
          ((activeRefMode.variants?.length ?? 0) > 0 ||
            activeRefMode.strength != null) && (
            <div className="grid grid-cols-2 max-desktop:grid-cols-1 gap-2.5">
              {(activeRefMode.variants?.length ?? 0) > 0 && (
                <div className="field gap-1 text-xs text-ink-soft">
                  <span>{t("Reference variant")}</span>
                  <Select
                    compact
                    ariaLabel={t("Reference variant")}
                    value={
                      activeRefMode.variants.includes(run.referenceVariant)
                        ? run.referenceVariant
                        : activeRefMode.variants[0]
                    }
                    options={activeRefMode.variants.map((variant) => ({
                      value: variant,
                      label: activeRefMode.variant_text?.[variant]?.label ?? variant,
                    }))}
                    onChange={(next) => updateRun("referenceVariant", next)}
                  />
                </div>
              )}
              {activeRefMode.strength != null && (
                <label className="field gap-1 text-xs text-ink-soft">
                  <span>{t("Reference strength")}</span>
                  <input
                    type="number"
                    min={activeRefMode.strength[0]}
                    max={activeRefMode.strength[1]}
                    step={0.05}
                    value={run.referenceStrength || "1.0"}
                    onChange={(event) =>
                      updateRun("referenceStrength", event.target.value)
                    }
                  />
                </label>
              )}
            </div>
          )}

        {!activeRefMode?.alpha_output && (
          <div className="field gap-1 text-xs text-ink-soft">
            <span>{t("Output quality mode")}</span>
            <Select
              compact
              ariaLabel={t("Output quality mode")}
              value={run.draft ? "draft" : "final"}
              options={[
                {
                  value: "draft",
                  label: t("Fast base drafts (promote winners to 4K)"),
                },
                { value: "final", label: t("Full 4K final images") },
              ]}
              onChange={(next) => {
                const isDraft = next === "draft";
                updateRun("draft", isDraft);
                if (!isDraft && !run.seedvr2) {
                  updateRun("seedvr2", true);
                }
              }}
            />
          </div>
        )}

        {!activeRefMode?.alpha_output &&
          !run.draft &&
          enhancementPresets.length > 0 && (
            <div className="field gap-1 text-xs text-ink-soft">
              <span>{t("Refinish pipeline")}</span>
              <Select
                compact
                ariaLabel={t("Refinish pipeline")}
                value={run.enhancementPreset}
                options={[
                  { value: "default", label: t("Default 4K") },
                  ...enhancementPresets.map((preset) => ({
                    value: preset.id,
                    label: serviceLabel(preset.label, locale, t),
                  })),
                ]}
                onChange={(next) => updateRun("enhancementPreset", next)}
              />
            </div>
          )}

        {activeRefMode?.source_canvas && (
          <div className="field gap-1 text-xs text-ink-soft">
            <span>{t("Edit working resolution")}</span>
            <Select
              compact
              ariaLabel={t("Edit working resolution")}
              value={run.referenceResolution}
              options={[
                { value: "", label: t("Auto") },
                ...(editResolution
                  ? editResolutionSelectOptions(editResolution, t)
                  : []),
              ]}
              onChange={(next) => updateRun("referenceResolution", next)}
            />
          </div>
        )}

        {activeRefMode?.source_canvas && (
          <label className="inline-flex items-center gap-2 text-sm text-ink cursor-pointer">
            <input
              type="checkbox"
              checked={run.useSourceSize}
              onChange={(event) => updateRun("useSourceSize", event.target.checked)}
            />
            <span>{t("Match source photo size")}</span>
          </label>
        )}

        {(!activeRefMode?.source_canvas || !run.useSourceSize) && (
          <div className="flex flex-col gap-2">
            {sizes.length > 0 && (
              <div className="field gap-1 text-xs text-ink-soft">
                <span>{t("Canvas preset")}</span>
                <Select
                  compact
                  ariaLabel={t("Canvas preset")}
                  value=""
                  options={[
                    { value: "", label: t("Custom dimensions") },
                    ...sizes.map((preset, index) => ({
                      value: String(index),
                      label: `${serviceLabel(preset.label, locale, t)} (${preset.width}×${preset.height})`,
                    })),
                  ]}
                  onChange={(next) => {
                    const preset = sizes[Number(next)];
                    if (preset) {
                      updateRun("width", String(preset.width));
                      updateRun("height", String(preset.height));
                    }
                  }}
                />
              </div>
            )}
            <div className="grid grid-cols-2 max-desktop:grid-cols-1 gap-2.5">
              <label className="field gap-1 text-xs text-ink-soft">
                <span>{t("Width")}</span>
                <input
                  type="number"
                  min={outputSide?.min}
                  max={outputSide?.max}
                  step={16}
                  value={run.width}
                  onChange={(event) => updateRun("width", event.target.value)}
                />
              </label>
              <label className="field gap-1 text-xs text-ink-soft">
                <span>{t("Height")}</span>
                <input
                  type="number"
                  min={outputSide?.min}
                  max={outputSide?.max}
                  step={16}
                  value={run.height}
                  onChange={(event) => updateRun("height", event.target.value)}
                />
              </label>
            </div>
          </div>
        )}

        <div className="grid grid-cols-2 max-desktop:grid-cols-1 gap-2.5">
          <div className="field gap-1 text-xs text-ink-soft">
            <span>{t("Seed strategy")}</span>
            <Select
              compact
              ariaLabel={t("Seed strategy")}
              value={run.seedStrategy}
              options={[
                { value: "incremental", label: t("Incremental") },
                { value: "random", label: t("Random") },
                { value: "fixed", label: t("Fixed") },
              ]}
              onChange={(next) =>
                updateRun("seedStrategy", next as WorkflowSeedStrategy)
              }
            />
          </div>
          <label className="field gap-1 text-xs text-ink-soft">
            <span>{t("Base seed")}</span>
            <input
              type="number"
              min={0}
              value={run.baseSeed}
              placeholder={t("Auto")}
              onChange={(event) => updateRun("baseSeed", event.target.value)}
            />
          </label>
        </div>

        <label className="field gap-1 text-xs text-ink-soft">
          <span>{t("Sampling steps")}</span>
          <input
            type="number"
            min={steps.minimum}
            max={steps.maximum ?? undefined}
            value={steps.fixedSteps ?? run.steps}
            disabled={steps.fixedSteps !== null}
            placeholder={t("Model default")}
            onChange={(event) => updateRun("steps", event.target.value)}
          />
        </label>

        {(selectedBackend?.backend_params ?? []).length > 0 && (
          <div className="flex flex-col gap-2 pt-2 border-t border-t-line">
            {(selectedBackend?.backend_params ?? []).map((paramId) => (
              <label key={paramId} className="inline-flex items-center gap-2 text-sm text-ink cursor-pointer">
                <input
                  type="checkbox"
                  checked={Boolean(run.toggles[paramId])}
                  onChange={(event) =>
                    updateRun("toggles", {
                      ...run.toggles,
                      [paramId]: event.target.checked,
                    })
                  }
                />
                <span>
                  {serviceLabel(toggleLabels[paramId] ?? paramId, locale, t)}
                </span>
              </label>
            ))}
          </div>
        )}

        <div className="flex flex-col gap-2 pt-2 border-t border-t-line">
          {!run.draft && !activeRefMode?.alpha_output && (
            <label className="inline-flex items-center gap-2 text-sm text-ink cursor-pointer">
              <input
                type="checkbox"
                checked={run.seedvr2}
                onChange={(event) => updateRun("seedvr2", event.target.checked)}
              />
              <span>{t("SeedVR2 4K upscale")}</span>
            </label>
          )}
          <label className="inline-flex items-center gap-2 text-sm text-ink cursor-pointer">
            <input
              type="checkbox"
              checked={run.tonalBalance}
              onChange={(event) =>
                updateRun("tonalBalance", event.target.checked)
              }
            />
            <span>{t("Tonal balance")}</span>
          </label>
        </div>

        {submitError && (
          <Notice tone="danger" compact role="alert">
            {submitError}
          </Notice>
        )}

        <button
          type="button"
          className="button button--primary w-full mt-1 justify-center"
          disabled={
            submitting ||
            previewLoading ||
            Boolean(previewError) ||
            !selectedModel ||
            (preview?.item_count ?? estimatedItems) === 0
          }
          onClick={handleLaunch}
        >
          <Play size={15} aria-hidden="true" />
          <span>
            {submitting
              ? t("Launching…")
              : t("Launch {count} jobs", {
                  count: preview?.item_count ?? estimatedItems,
                })}
          </span>
        </button>
      </aside>
    </section>
  );
}
