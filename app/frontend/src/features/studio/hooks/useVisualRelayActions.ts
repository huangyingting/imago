import type { ActionDispatch, Dispatch, RefObject, SetStateAction } from "react";
import type { GenerationFormValues } from "../../../lib/generation";
import type {
  ComposerChoiceOption,
  VisualRelayMode,
  VisualRelayPresetOption,
} from "../../../types/api";
import { matchingVisualRelayPreset } from "../domain/hydration";
import type { StudioFormEvent } from "../state/studioFormReducer";

export interface UseVisualRelayActionsInputs {
  dispatchForm: ActionDispatch<[event: StudioFormEvent]>;
  generatedVisualRelayModes: ComposerChoiceOption<"fast" | "fidelity">[];
  lastVisualRelayModeRef: RefObject<"fast" | "fidelity">;
  setSubmitError: Dispatch<SetStateAction<string | null>>;
  visualRelayPresets: { source: VisualRelayPresetOption[]; target: VisualRelayPresetOption[]; } | undefined;
}

/** Visual Relay preset selection and prefix customization. */
export function useVisualRelayActions({
  dispatchForm,
  generatedVisualRelayModes,
  lastVisualRelayModeRef,
  setSubmitError,
  visualRelayPresets,
}: UseVisualRelayActionsInputs) {
  const preferredVisualRelayMode = ():
    | Exclude<VisualRelayMode, "off">
    | null => {
    const preferred = generatedVisualRelayModes.find(
      (mode) => mode.id === lastVisualRelayModeRef.current,
    );
    return preferred?.id ?? generatedVisualRelayModes[0]?.id ?? null;
  };

  const selectVisualRelayPreset = (
    stage: "source" | "target",
    presetId: string,
  ) => {
    const preset = visualRelayPresets?.[stage].find(
      (entry) => entry.id === presetId,
    );
    const updates: Partial<GenerationFormValues> = stage === "source"
      ? {
          visualRelaySourcePreset: presetId,
          ...(preset ? { visualRelaySourcePrefix: preset.prefix } : {}),
        }
      : {
          visualRelayTargetPreset: presetId,
          ...(preset ? { visualRelayTargetPrefix: preset.prefix } : {}),
        };
    dispatchForm({ type: "patch-fields", values: updates });
    setSubmitError(null);
  };

  const customizeVisualRelayPrefix = (
    stage: "source" | "target",
    prefix: string,
  ) => {
    const updates: Partial<GenerationFormValues> = stage === "source"
      ? {
          visualRelaySourcePreset: matchingVisualRelayPreset(
            prefix,
            visualRelayPresets?.source,
          ),
          visualRelaySourcePrefix: prefix,
        }
      : {
          visualRelayTargetPreset: matchingVisualRelayPreset(
            prefix,
            visualRelayPresets?.target,
          ),
          visualRelayTargetPrefix: prefix,
        };
    dispatchForm({ type: "patch-fields", values: updates });
    setSubmitError(null);
  };

  return {
    customizeVisualRelayPrefix,
    preferredVisualRelayMode,
    selectVisualRelayPreset,
  };
}
