import type { ChangeEvent, Dispatch, RefObject, SetStateAction } from "react";
import { api, errorMessage } from "../../../lib/api";
import { formatBytes } from "../../../lib/format";
import type {
  ActiveVisualGuidanceSource,
  GenerationField,
  GenerationFormValues,
  VisualGuidanceSource,
} from "../../../lib/generation";
import type { ComposerOptions, IdentityReference } from "../../../types/api";
import type { ComposerTextParams } from "../text";

export interface UseStructureReferenceInputs {
  c: (key: string, params?: ComposerTextParams) => string;
  lastVisualGuidanceSourceRef: RefObject<ActiveVisualGuidanceSource>;
  latestValuesRef: RefObject<GenerationFormValues>;
  latestVisualGuidanceSourceRef: RefObject<VisualGuidanceSource>;
  options: ComposerOptions | null;
  setField: <K extends keyof GenerationFormValues>(field: K, value: GenerationFormValues[K]) => void;
  setStructureReference: Dispatch<SetStateAction<IdentityReference | null>>;
  setStructureUploadBusy: Dispatch<SetStateAction<boolean>>;
  setStructureUploadError: Dispatch<SetStateAction<string | null>>;
  setSubmitError: Dispatch<SetStateAction<string | null>>;
  setTouched: Dispatch<SetStateAction<Set<GenerationField>>>;
  setVisualGuidanceSource: Dispatch<SetStateAction<VisualGuidanceSource>>;
}

/** Upload and removal of the structure-control reference image. */
export function useStructureReference({
  c,
  lastVisualGuidanceSourceRef,
  latestValuesRef,
  latestVisualGuidanceSourceRef,
  options,
  setField,
  setStructureReference,
  setStructureUploadBusy,
  setStructureUploadError,
  setSubmitError,
  setTouched,
  setVisualGuidanceSource,
}: UseStructureReferenceInputs) {
  const uploadStructureReference = async (
    event: ChangeEvent<HTMLInputElement>,
  ) => {
    const file = event.currentTarget.files?.[0];
    event.currentTarget.value = "";
    if (!file) return;
    const capability = options?.structure_control;
    if (!capability?.available) {
      setStructureUploadError(
        c("Structure reference is unavailable on this worker."),
      );
      return;
    }
    if (!["image/png", "image/jpeg", "image/webp"].includes(file.type)) {
      setStructureUploadError(c("Choose a PNG, JPEG, or WebP image."));
      return;
    }
    if (file.size > capability.max_upload_bytes) {
      setStructureUploadError(
        c("Image must be at most {size}.", {
          size: formatBytes(capability.max_upload_bytes),
        }),
      );
      return;
    }
    setStructureUploadBusy(true);
    setStructureUploadError(null);
    try {
      const response = await api.uploadStructureReference(file);
      setStructureReference(response.reference);
      const currentValues = latestValuesRef.current;
      const currentGuidanceSource =
        latestVisualGuidanceSourceRef.current;
      const referenceStillAvailable = (
        capability.modes ?? [{
          id: "fast" as const,
          label: "Fast",
          description: "",
          available: true,
          compatible_models: capability.compatible_models,
        }]
      ).some(
        (mode) =>
          mode.available !== false &&
          mode.compatible_models.includes(currentValues.model),
      );
      if (
        currentValues.tiledRedrawEnabled ||
        !referenceStillAvailable
      ) {
        if (currentGuidanceSource === "reference") {
          setVisualGuidanceSource("off");
          setField("visualRelayMode", "off");
        }
        return;
      }
      if (
        currentGuidanceSource !== "reference" ||
        currentValues.visualRelayMode !== "off"
      ) {
        return;
      }
      lastVisualGuidanceSourceRef.current = "reference";
      setField(
        "structureControlType",
        capability.default_type,
      );
      setField(
        "structureControlMode",
        capability.default_mode ?? "fast",
      );
      setField("visualRelayMode", "off");
      setTouched((current) => {
        const next = new Set(current);
        next.delete("structureControl");
        return next;
      });
      setSubmitError(null);
    } catch (error) {
      setStructureUploadError(errorMessage(error));
    } finally {
      setStructureUploadBusy(false);
    }
  };

  const removeStructureReference = () => {
    setStructureReference(null);
    setStructureUploadError(null);
    setSubmitError(null);
  };

  return {
    removeStructureReference,
    uploadStructureReference,
  };
}
