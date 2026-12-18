import {
  INITIAL_GENERATION_FORM,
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
      return {
        overrides,
        values: { ...event.values, ...overrides },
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
