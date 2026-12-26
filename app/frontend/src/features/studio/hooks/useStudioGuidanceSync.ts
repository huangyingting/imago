import {
  type Dispatch,
  type RefObject,
  type SetStateAction,
  useEffect,
} from "react";

import type {
  ActiveVisualGuidanceSource,
  GenerationFormValues,
  VisualGuidanceSource,
} from "../../../lib/generation";
import type {
  ComposerChoiceOption,
  ComposerOptions,
  IdentityReference,
  VisualRelayMode,
} from "../../../types/api";

type StructureControlModeChoice = NonNullable<
  ComposerOptions["structure_control"]
>["modes"][number];

export interface UseStudioGuidanceSyncOptions {
  options: ComposerOptions | null;
  visualGuidanceSource: VisualGuidanceSource;
  setVisualGuidanceSource: Dispatch<SetStateAction<VisualGuidanceSource>>;
  lastVisualGuidanceSourceRef: RefObject<ActiveVisualGuidanceSource>;
  lastVisualRelayModeRef: RefObject<VisualRelayMode>;
  visualRelayMode: VisualRelayMode;
  generatedVisualRelayModes: ComposerChoiceOption<
    Exclude<VisualRelayMode, "off">
  >[];
  structureControlSourceAvailable: boolean;
  structureControlModes: StructureControlModeChoice[];
  structureReference: IdentityReference | null;
  structureControlMode: GenerationFormValues["structureControlMode"];
  tiledRedrawEnabled: boolean;
  setField: <K extends keyof GenerationFormValues>(
    field: K,
    value: GenerationFormValues[K],
  ) => void;
  setStructureUploadError: Dispatch<SetStateAction<string | null>>;
  setSubmitError: Dispatch<SetStateAction<string | null>>;
}

/**
 * Keeps visual guidance source, relay mode, structure control mode, and
 * tiled-redraw exclusivity reconciled when backend options or toggles change.
 */
export function useStudioGuidanceSync({
  options,
  visualGuidanceSource,
  setVisualGuidanceSource,
  lastVisualGuidanceSourceRef,
  lastVisualRelayModeRef,
  visualRelayMode,
  generatedVisualRelayModes,
  structureControlSourceAvailable,
  structureControlModes,
  structureReference,
  structureControlMode,
  tiledRedrawEnabled,
  setField,
  setStructureUploadError,
  setSubmitError,
}: UseStudioGuidanceSyncOptions): void {
  useEffect(() => {
    if (visualRelayMode === "off") return;
    lastVisualRelayModeRef.current = visualRelayMode;
    lastVisualGuidanceSourceRef.current = "generated";
    if (visualGuidanceSource !== "generated") {
      setVisualGuidanceSource("generated");
    }
  }, [
    lastVisualGuidanceSourceRef,
    lastVisualRelayModeRef,
    setVisualGuidanceSource,
    visualGuidanceSource,
    visualRelayMode,
  ]);

  useEffect(() => {
    if (!options || visualGuidanceSource === "off") return;
    const generatedAvailable = generatedVisualRelayModes.length > 0;
    const referenceAvailable = structureControlSourceAvailable;
    if (visualGuidanceSource === "generated") {
      if (!generatedAvailable) {
        if (referenceAvailable) {
          lastVisualGuidanceSourceRef.current = "reference";
          setVisualGuidanceSource("reference");
          setField("visualRelayMode", "off");
        } else {
          setVisualGuidanceSource("off");
          setField("visualRelayMode", "off");
        }
      } else if (
        !generatedVisualRelayModes.some((mode) => mode.id === visualRelayMode)
      ) {
        const mode = generatedVisualRelayModes[0].id;
        lastVisualRelayModeRef.current = mode;
        setField("visualRelayMode", mode);
      }
    } else if (visualGuidanceSource === "reference" && !referenceAvailable) {
      if (generatedAvailable) {
        const mode = generatedVisualRelayModes[0].id;
        lastVisualGuidanceSourceRef.current = "generated";
        lastVisualRelayModeRef.current = mode;
        setVisualGuidanceSource("generated");
        setField("visualRelayMode", mode);
      } else {
        setVisualGuidanceSource("off");
      }
    }
  }, [
    generatedVisualRelayModes,
    lastVisualGuidanceSourceRef,
    lastVisualRelayModeRef,
    options,
    setField,
    setVisualGuidanceSource,
    structureControlSourceAvailable,
    visualGuidanceSource,
    visualRelayMode,
  ]);

  useEffect(() => {
    if (
      !structureReference ||
      structureControlModes.length === 0 ||
      structureControlModes.some((mode) => mode.id === structureControlMode)
    ) {
      return;
    }
    setField("structureControlMode", structureControlModes[0].id);
  }, [
    setField,
    structureControlMode,
    structureControlModes,
    structureReference,
  ]);

  useEffect(() => {
    if (!tiledRedrawEnabled || visualGuidanceSource === "off") {
      return;
    }
    lastVisualGuidanceSourceRef.current = visualGuidanceSource;
    if (visualRelayMode !== "off") {
      lastVisualRelayModeRef.current = visualRelayMode;
    }
    setVisualGuidanceSource("off");
    setField("visualRelayMode", "off");
    setStructureUploadError(null);
    setSubmitError(null);
  }, [
    lastVisualGuidanceSourceRef,
    lastVisualRelayModeRef,
    setField,
    setStructureUploadError,
    setSubmitError,
    setVisualGuidanceSource,
    tiledRedrawEnabled,
    visualGuidanceSource,
    visualRelayMode,
  ]);
}
