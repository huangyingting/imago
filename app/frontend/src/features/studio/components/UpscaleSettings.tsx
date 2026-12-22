import { Select } from "../../../components/Select";
import { SettingsSection } from "../../../components/SettingsSection";
import type { GenerationField, GenerationFormValues } from "../../../lib/generation";
import type {
  ComposerOptions,
  EnhancementSettings,
  SizePresetOption,
  StudioWorkflowDefinition,
} from "../../../types/api";
import type { StudioSettingsGroup } from "../domain/sections";
import type { ComposerTextParams } from "../text";
import { PipelineControls } from "./PipelineControls";
import {
  StudioField as Field,
  studioControlDescription as controlDescription,
} from "./StudioField";

interface UpscaleSettingsProps {
  /** DOM id of the section; StudioSettingsOrder groups sections by it. */
  id: string;
  activeWorkflow: StudioWorkflowDefinition | null;
  c: (key: string, params?: ComposerTextParams) => string;
  displayedError: (field: GenerationField) => string | undefined;
  imagePipelineSummary: string;
  latentControlsAvailable: boolean;
  openSettings: Set<StudioSettingsGroup>;
  options: ComposerOptions | null;
  selectEnhancementPreset: (presetId: string) => void;
  selectedEnhancementPreset: { id: string; revision: number; label: string; description: string; sizes?: SizePresetOption[]; settings: EnhancementSettings; } | undefined;
  setEnhancementField: <K extends keyof GenerationFormValues>(field: K, value: GenerationFormValues[K]) => void;
  setEnhancementFields: (updates: Partial<GenerationFormValues>) => void;
  setPipelineStage: (stage: "modelUpscaleEnabled" | "tiledRedrawEnabled" | "seedvr2Enabled" | "blendEnabled" | "colorMatchEnabled", enabled: boolean) => void;
  styleReferenceEnabled: boolean;
  toggleSettings: (group: StudioSettingsGroup) => void;
  touch: (field: GenerationField) => void;
  values: GenerationFormValues;
}

/** Enhancement preset and upscale pipeline settings. */
export function UpscaleSettings({
  id,
  activeWorkflow,
  c,
  displayedError,
  imagePipelineSummary,
  latentControlsAvailable,
  openSettings,
  options,
  selectEnhancementPreset,
  selectedEnhancementPreset,
  setEnhancementField,
  setEnhancementFields,
  setPipelineStage,
  styleReferenceEnabled,
  toggleSettings,
  touch,
  values,
}: UpscaleSettingsProps) {
  return (
  <SettingsSection
    id={id}
    title={c("Image pipeline")}
    summary={imagePipelineSummary}
    open={openSettings.has("upscale")}
    onToggle={() => toggleSettings("upscale")}
  >
    <div className="advanced-grid">
      <Field
        id="pipeline-preset"
        label={c("Processing type")}
        inline
        error={displayedError("tiledRedrawEnabled")}
        hint={c(
          "Choose a processing type, then adjust its parameters.",
        )}
        className="field--wide"
      >
        <Select
          id="pipeline-preset"
          compact
          disabled={styleReferenceEnabled}
          value={selectedEnhancementPreset?.id ?? "custom"}
          invalid={Boolean(
            displayedError("tiledRedrawEnabled"),
          )}
          describedBy={controlDescription(
            "pipeline-preset",
            displayedError("tiledRedrawEnabled"),
          )}
          onChange={selectEnhancementPreset}
          options={[
            ...(!selectedEnhancementPreset
              ? [
                  {
                    value: "custom",
                    label: c("Custom"),
                    hint: c(
                      "This combination of stages has no named processing type.",
                    ),
                  },
                ]
              : []),
            ...(options?.enhancement?.presets ?? [])
              .filter((preset) => latentControlsAvailable || (options?.enhancement?.refinement_models?.length ?? 0) > 0 || !preset.settings.tiled_redraw.enabled).map(
              (preset) => ({
                value: preset.id,
                label: c(preset.label),
                hint: c(preset.description),
              }),
            ),
          ]}
        />
      </Field>
      <PipelineControls values={values} options={options} onChange={setEnhancementField} onFields={setEnhancementFields} onStage={setPipelineStage} onBlur={touch} errorFor={displayedError} text={c} />
      {values.modelUpscaleEnabled && (
        <>
          <Field
            id="model-upscale-model"
            label={c("Upscale model")}
            inline
            error={displayedError("modelUpscaleModel")}
            className="field--wide"
          >
            {(() => {
              const upscaleModelChoices =
                options?.enhancement?.upscale_model_options?.map(
                  (model) => ({
                    value: model.id,
                    label: c(model.label),
                    hint: model.description
                      ? c(model.description)
                      : undefined,
                  }),
                ) ??
                (options?.enhancement?.upscale_models ?? []).map(
                  (model) => ({ value: model, label: model }),
                );
              // Show the value that will be sent; a recipe from another node
              // may name an upscaler this node does not have.
              const installed = upscaleModelChoices.some(
                (item) => item.value === values.modelUpscaleModel,
              );
              if (!installed && values.modelUpscaleModel) {
                upscaleModelChoices.push({
                  value: values.modelUpscaleModel,
                  label: c("{model} (not installed)", {
                    model: values.modelUpscaleModel,
                  }),
                });
              }
              return (
                <Select
                  id="model-upscale-model"
                  compact
                  value={values.modelUpscaleModel}
                  onChange={(value) =>
                    setEnhancementField("modelUpscaleModel", value)
                  }
                  options={upscaleModelChoices}
                  invalid={
                    !installed || Boolean(displayedError("modelUpscaleModel"))
                  }
                  describedBy={controlDescription(
                    "model-upscale-model",
                    displayedError("modelUpscaleModel"),
                  )}
                />
              );
            })()}
          </Field>
          <Field
            id="model-upscale-resolution"
            label={c("Output longest side")}
            inline
            error={
              displayedError("modelUpscaleResolution") ??
              displayedError("modelUpscaleEnabled")
            }
            className="field--wide"
          >
            <input
              id="model-upscale-resolution"
              type="number"
              min={options?.limits.enhancement.model_upscale.resolution.min}
              max={options?.limits.enhancement.model_upscale.resolution.max}
              step="1"
              value={values.modelUpscaleResolution}
              onChange={(event) =>
                setEnhancementField(
                  "modelUpscaleResolution",
                  event.target.value,
                )
              }
              onBlur={() => touch("modelUpscaleResolution")}
              aria-invalid={Boolean(
                displayedError("modelUpscaleResolution"),
              )}
              aria-describedby={controlDescription(
                "model-upscale-resolution",
                displayedError("modelUpscaleResolution") ??
                  displayedError("modelUpscaleEnabled"),
              )}
            />
          </Field>
        </>
      )}
    </div>
  </SettingsSection>
  );
}
