import type { GenerationFormValues } from "../../../lib/generation";
import { defaultRedrawFields, dlss5FormValues, generationFormFromEnhancement } from "../../../lib/generation/form";
import type { ModelBackend, SizePresetOption } from "../../../types/api";
import { enhancementTypeFields, remapFraming } from "../domain/presentation";
import type { StudioForm } from "./studioForm";

export interface UseEnhancementActionsInputs {
  form: StudioForm;
  selectedBackend: ModelBackend | undefined;
  sizes: SizePresetOption[];
  standardSizes: SizePresetOption[];
}

/** Enhancement preset selection and per-stage pipeline settings, including refine-model defaults. */
export function useEnhancementActions({
  form,
  selectedBackend,
  sizes,
  standardSizes,
}: UseEnhancementActionsInputs) {
  const {
    dispatchForm,
    options,
    setSubmitError,
    values,
  } = form;
  const selectEnhancementPreset = (presetId: string) => {
    const preset = options?.enhancement.presets.find(
      (entry) => entry.id === presetId,
    );
    if (!preset) return;
    // A model's own framing presets win over an enhancement preset's sizes.
    const targetSizes = selectedBackend?.sizes ?? preset.sizes ?? standardSizes;
    let next = remapFraming(
      {
        ...values,
        ...generationFormFromEnhancement(preset.settings),
        ...dlss5FormValues(values),
      },
      sizes,
      targetSizes,
    );
    if (next.tiledRedrawEnabled && !next.tiledRedrawModel) {
      next = { ...next, ...defaultRedrawFields(selectedBackend, options, next.width, next.height) };
    }
    dispatchForm({ type: "replace-values", values: next });
    setSubmitError(null);
  };

  const setColorMatchEnabled = (enabled: boolean) => {
    setEnhancementFields({ colorMatchEnabled: enabled });
  };

  const setEnhancementFields = (updates: Partial<GenerationFormValues>) => {
    const next = { ...values, ...updates };
    dispatchForm({ type: "patch-fields", values: {
      ...updates,
      ...enhancementTypeFields(options?.enhancement.presets ?? [], next),
    } });
    setSubmitError(null);
  };

  const setEnhancementField = <K extends keyof GenerationFormValues,>(field: K, value: GenerationFormValues[K]) => {
    setEnhancementFields({ [field]: value });
  };

  const setPipelineStage = (stage: "modelUpscaleEnabled" | "tiledRedrawEnabled" | "seedvr2Enabled" | "blendEnabled" | "colorMatchEnabled", enabled: boolean) => {
    if (stage === "colorMatchEnabled") {
      setColorMatchEnabled(enabled);
      return;
    }
    const updates: Partial<GenerationFormValues> = { [stage]: enabled };
    if (stage === "modelUpscaleEnabled" && enabled) {
      Object.assign(updates, { tiledRedrawEnabled: false, colorMatchEnabled: false, seedvr2Enabled: false, blendEnabled: false });
    } else if (enabled && ["tiledRedrawEnabled", "seedvr2Enabled", "blendEnabled"].includes(stage)) {
      updates.modelUpscaleEnabled = false;
    }
    if (stage === "tiledRedrawEnabled" && enabled && !values.tiledRedrawModel) {
      Object.assign(updates, defaultRedrawFields(selectedBackend, options, values.width, values.height));
    }
    if (stage === "tiledRedrawEnabled" && !enabled) updates.colorMatchEnabled = false;
    if (stage === "seedvr2Enabled" && !enabled) updates.blendEnabled = false;
    if (stage === "blendEnabled" && enabled) updates.seedvr2Enabled = true;
    setEnhancementFields(updates);
  };

  return {
    selectEnhancementPreset,
    setEnhancementField,
    setEnhancementFields,
    setPipelineStage,
  };
}
