import {
  ArrowLeft,
  Play,
  RotateCcw,
} from "lucide-react";

import { editResolutionSelectOptions } from "../../../components/EditResolutionOptions";
import { Select } from "../../../components/Select";
import { Button, Field, IconButton, Notice, Switch } from "../../../components/ui";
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
          <Button
            variant="secondary"
            size="small"
            icon={<ArrowLeft size={14} aria-hidden="true" />}
            onClick={() => setStep(2)}
          >
            <span>{t("Edit inputs")}</span>
          </Button>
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
                  <Button
                    variant="text"
                    onClick={() =>
                      setShots((prev) =>
                        prev.map((shot) => ({ ...shot, enabled: true })),
                      )
                    }
                  >
                    {t("Select all")}
                  </Button>
                  <Button
                    variant="text"
                    onClick={() =>
                      setShots((prev) =>
                        prev.map((shot) => ({ ...shot, enabled: false })),
                      )
                    }
                  >
                    {t("Clear all")}
                  </Button>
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
                        <IconButton
                          label={t("Reset prompt to default")}
                          tooltipPlacement="top"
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
                        </IconButton>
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

        <Field id="wf-review-run-name" label={t("Run name")}>
          <input
            id="wf-review-run-name"
            type="text"
            value={runName}
            onChange={(event) => setRunName(event.target.value)}
          />
        </Field>

        <Field id="wf-review-model" label={t("Model")}>
          <Select
            id="wf-review-model"
            compact
            ariaLabel={t("Model")}
            value={selectedModel}
            options={selectedTemplate.eligible_models.map((modelId) => ({
              value: modelId,
              label: modelDisplayName(modelId, modelBackends),
            }))}
            onChange={setSelectedModel}
          />
        </Field>

        {activeRefMode &&
          ((activeRefMode.variants?.length ?? 0) > 0 ||
            activeRefMode.strength != null) && (
            <div className="grid grid-cols-2 max-desktop:grid-cols-1 gap-2.5">
              {(activeRefMode.variants?.length ?? 0) > 0 && (
                <Field id="wf-review-ref-variant" label={t("Reference variant")}>
                  <Select
                    id="wf-review-ref-variant"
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
                </Field>
              )}
              {activeRefMode.strength != null && (
                <Field id="wf-review-ref-strength" label={t("Reference strength")}>
                  <input
                    id="wf-review-ref-strength"
                    type="number"
                    min={activeRefMode.strength[0]}
                    max={activeRefMode.strength[1]}
                    step={0.05}
                    value={run.referenceStrength || "1.0"}
                    onChange={(event) =>
                      updateRun("referenceStrength", event.target.value)
                    }
                  />
                </Field>
              )}
            </div>
          )}

        {!activeRefMode?.alpha_output && (
          <Field id="wf-review-quality" label={t("Output quality mode")}>
            <Select
              id="wf-review-quality"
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
          </Field>
        )}

        {!activeRefMode?.alpha_output &&
          !run.draft &&
          enhancementPresets.length > 0 && (
            <Field id="wf-review-refinish" label={t("Refinish pipeline")}>
              <Select
                id="wf-review-refinish"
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
            </Field>
          )}

        {activeRefMode?.source_canvas && (
          <Field id="wf-review-edit-res" label={t("Edit working resolution")}>
            <Select
              id="wf-review-edit-res"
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
          </Field>
        )}

        {activeRefMode?.source_canvas && (
          <Switch
            checked={run.useSourceSize}
            onChange={(checked) => updateRun("useSourceSize", checked)}
            label={t("Match source photo size")}
          />
        )}

        {(!activeRefMode?.source_canvas || !run.useSourceSize) && (
          <div className="flex flex-col gap-2">
            {sizes.length > 0 && (
              <Field id="wf-review-canvas-preset" label={t("Canvas preset")}>
                <Select
                  id="wf-review-canvas-preset"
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
              </Field>
            )}
            <div className="grid grid-cols-2 max-desktop:grid-cols-1 gap-2.5">
              <Field id="wf-review-width" label={t("Width")}>
                <input
                  id="wf-review-width"
                  type="number"
                  min={outputSide?.min}
                  max={outputSide?.max}
                  step={16}
                  value={run.width}
                  onChange={(event) => updateRun("width", event.target.value)}
                />
              </Field>
              <Field id="wf-review-height" label={t("Height")}>
                <input
                  id="wf-review-height"
                  type="number"
                  min={outputSide?.min}
                  max={outputSide?.max}
                  step={16}
                  value={run.height}
                  onChange={(event) => updateRun("height", event.target.value)}
                />
              </Field>
            </div>
          </div>
        )}

        <div className="grid grid-cols-2 max-desktop:grid-cols-1 gap-2.5">
          <Field id="wf-review-seed-strategy" label={t("Seed strategy")}>
            <Select
              id="wf-review-seed-strategy"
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
          </Field>
          <Field id="wf-review-base-seed" label={t("Base seed")}>
            <input
              id="wf-review-base-seed"
              type="number"
              min={0}
              value={run.baseSeed}
              placeholder={t("Auto")}
              onChange={(event) => updateRun("baseSeed", event.target.value)}
            />
          </Field>
        </div>

        <Field id="wf-review-steps" label={t("Sampling steps")}>
          <input
            id="wf-review-steps"
            type="number"
            min={steps.minimum}
            max={steps.maximum ?? undefined}
            value={steps.fixedSteps ?? run.steps}
            disabled={steps.fixedSteps !== null}
            placeholder={t("Model default")}
            onChange={(event) => updateRun("steps", event.target.value)}
          />
        </Field>

        {(selectedBackend?.backend_params ?? []).length > 0 && (
          <div className="flex flex-col gap-2 pt-2 border-t border-t-line">
            {(selectedBackend?.backend_params ?? []).map((paramId) => (
              <Switch
                key={paramId}
                checked={Boolean(run.toggles[paramId])}
                onChange={(checked) =>
                  updateRun("toggles", {
                    ...run.toggles,
                    [paramId]: checked,
                  })
                }
                label={serviceLabel(toggleLabels[paramId] ?? paramId, locale, t)}
              />
            ))}
          </div>
        )}

        <div className="flex flex-col gap-2 pt-2 border-t border-t-line">
          {!run.draft && !activeRefMode?.alpha_output && (
            <Switch
              checked={run.seedvr2}
              onChange={(checked) => updateRun("seedvr2", checked)}
              label={t("SeedVR2 4K upscale")}
            />
          )}
          <Switch
            checked={run.tonalBalance}
            onChange={(checked) => updateRun("tonalBalance", checked)}
            label={t("Tonal balance")}
          />
        </div>

        {submitError && (
          <Notice tone="danger" compact role="alert">
            {submitError}
          </Notice>
        )}

        <Button
          variant="primary"
          className="w-full mt-1 justify-center"
          disabled={
            submitting ||
            previewLoading ||
            Boolean(previewError) ||
            !selectedModel ||
            (preview?.item_count ?? estimatedItems) === 0
          }
          icon={<Play size={15} aria-hidden="true" />}
          onClick={handleLaunch}
        >
          <span>
            {submitting
              ? t("Launching…")
              : t("Launch {count} jobs", {
                  count: preview?.item_count ?? estimatedItems,
                })}
          </span>
        </Button>
      </aside>
    </section>
  );
}
