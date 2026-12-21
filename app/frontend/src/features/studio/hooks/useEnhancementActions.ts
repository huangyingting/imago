import type { ActionDispatch, Dispatch, SetStateAction } from "react";
import type { GenerationFormValues } from "../../../lib/generation";
import { dlss5FormValues, generationFormFromEnhancement } from "../../../lib/generation/form";
import type { ComposerOptions, ModelBackend, SizePresetOption } from "../../../types/api";
import { enhancementTypeFields, remapFraming } from "../domain/presentation";
import type { StudioFormEvent } from "../state/studioFormReducer";

export interface UseEnhancementActionsInputs {
  dispatchForm: ActionDispatch<[event: StudioFormEvent]>;
  options: ComposerOptions | null;
  selectedBackend: ModelBackend | undefined;
  setSubmitError: Dispatch<SetStateAction<string | null>>;
  sizes: SizePresetOption[];
  standardSizes: SizePresetOption[];
  values: GenerationFormValues;
}

/** Enhancement preset selection and per-stage pipeline settings, including refine-model defaults. */
export function useEnhancementActions({
  dispatchForm,
  options,
  selectedBackend,
  setSubmitError,
  sizes,
  standardSizes,
  values,
}: UseEnhancementActionsInputs) {
  const refineDefaultsPatch = (
    modelName: string,
    width: string,
    height: string,
  ): Partial<GenerationFormValues> => {
    const rd = options?.model_backends?.[modelName]?.refine_defaults;
    if (!rd) return {};
    const longestSide = Math.max(Number(width) || 0, Number(height) || 0);
    const upscaleBy = longestSide >= rd.large_canvas_threshold
      ? rd.large_canvas_upscale_by
      : rd.upscale_by;
    return {
      tiledRedrawSteps: String(rd.steps),
      tiledRedrawDenoise: String(rd.denoise),
      tiledRedrawSampler: rd.sampler,
      tiledRedrawScheduler: rd.scheduler,
      tiledRedrawUpscaleBy: String(upscaleBy),
      colorMatchEnabled: rd.color_match,
    };
  };

  const selectEnhancementPreset = (presetId: string) => {
    const preset = options?.enhancement?.presets.find(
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
    if (next.tiledRedrawEnabled) {
      const nativeRedraw = !selectedBackend || selectedBackend.capabilities.includes("finish.tiled-redraw");
      const refinementModels = options?.enhancement?.refinement_models ?? [];
      if (!nativeRedraw && !next.tiledRedrawModel && refinementModels.length > 0) {
        const picked = refinementModels[0];
        next = {
          ...next,
          tiledRedrawModel: picked,
          ...refineDefaultsPatch(picked, next.width, next.height),
        };
      } else if (nativeRedraw && !next.tiledRedrawModel && selectedBackend?.refine_defaults) {
        next = {
          ...next,
          ...refineDefaultsPatch(next.model, next.width, next.height),
        };
      }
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
      ...enhancementTypeFields(options?.enhancement?.presets ?? [], next),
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
      const nativeRedraw = !selectedBackend || selectedBackend.capabilities.includes("finish.tiled-redraw");
      const refinementModels = options?.enhancement?.refinement_models ?? [];
      if (!nativeRedraw && refinementModels.length > 0) {
        const picked = refinementModels[0];
        Object.assign(updates, {
          tiledRedrawModel: picked,
          ...refineDefaultsPatch(picked, values.width, values.height),
        });
      } else if (nativeRedraw && selectedBackend?.refine_defaults) {
        Object.assign(updates, refineDefaultsPatch(values.model, values.width, values.height));
      }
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
