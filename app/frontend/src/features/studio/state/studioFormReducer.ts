import {
  INITIAL_GENERATION_FORM,
  clampSteps,
  type GenerationFormValues,
} from "../../../lib/generation";
import type { ComposerOptions, LoraSelection } from "../../../types/api";
import { restoreVisualRelayPresetSelections } from "../domain/hydration";

export interface StudioFormState {
  values: GenerationFormValues;
  overrides: Partial<GenerationFormValues>;
}

export type StudioFormEvent =
  | {
      type: "hydrate-defaults";
      values: GenerationFormValues;
      visualRelayPresets?: ComposerOptions["visual_relay_presets"];
    modelBackends?: ComposerOptions["model_backends"];
    }
  | {
      type: "patch-fields";
      values: Partial<GenerationFormValues>;
    }
  | {
      type: "replace-values" | "apply-recipe";
      values: GenerationFormValues;
    }
  | {
      type: "update-loras";
      update: (loras: LoraSelection[]) => LoraSelection[];
    }
  | {
      type: "sync-overrides";
    };

export function initialStudioFormState(
  overrides: Partial<GenerationFormValues> = {},
): StudioFormState {
  return {
    values: { ...INITIAL_GENERATION_FORM, ...overrides },
    overrides: { ...overrides },
  };
}

export function studioFormReducer(
  state: StudioFormState,
  event: StudioFormEvent,
): StudioFormState {
  switch (event.type) {
    case "hydrate-defaults": {
      const overrides = restoreVisualRelayPresetSelections(
        state.overrides,
        event.visualRelayPresets,
      );
      const merged = { ...event.values, ...overrides };
      const backend = event.modelBackends?.[merged.model];
      if (backend && !backend.backend_params.includes("decode_vae") && !overrides.decodeVae) {
        merged.decodeVae = "";
      }
      if (backend) {
        // A remix or draft that picked another model starts from that
        // model's published presets for any sampling field it did not set.
        if (overrides.model && overrides.model !== event.values.model) {
          if (overrides.steps === undefined) merged.steps = String(backend.default_steps);
          if (overrides.cfg === undefined) merged.cfg = String(backend.default_cfg);
          if (overrides.sampler === undefined) merged.sampler = backend.default_sampler;
          if (overrides.scheduler === undefined) merged.scheduler = backend.default_scheduler;
        }
        if (merged.decodeVae && backend.decode_vaes && !backend.decode_vaes.includes(merged.decodeVae)) {
          merged.decodeVae = "";
        }
        // A recorded sampler or scheduler the model no longer declares falls
        // back to its published default.
        if (backend.samplers.length > 0 && !backend.samplers.includes(merged.sampler)) {
          merged.sampler = backend.default_sampler;
        }
        if (backend.schedulers.length > 0 && !backend.schedulers.includes(merged.scheduler)) {
          merged.scheduler = backend.default_scheduler;
        }
        merged.steps = String(clampSteps(Number(merged.steps), backend, merged.workflow));
      }
      return {
        overrides,
        values: merged,
      };
    }
    case "patch-fields":
      return {
        values: { ...state.values, ...event.values },
        overrides: { ...state.overrides, ...event.values },
      };
    case "replace-values":
    case "apply-recipe":
      return {
        values: event.values,
        overrides: { ...event.values },
      };
    case "update-loras": {
      const loras = event.update(state.values.loras);
      return {
        values: { ...state.values, loras },
        overrides: { ...state.overrides, loras },
      };
    }
    case "sync-overrides":
      return {
        ...state,
        overrides: { ...state.values },
      };
  }
}
