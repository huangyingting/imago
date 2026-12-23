import { imageTypeNames } from "../../../lib/imageDescription";
import {
  type ActionDispatch,
  type ChangeEvent,
  type Dispatch,
  type RefObject,
  type SetStateAction,
  useCallback,
  useRef,
} from "react";
import { api, errorMessage } from "../../../lib/api";
import { formatBytes } from "../../../lib/format";
import type { GenerationField, GenerationFormValues, VisualGuidanceSource } from "../../../lib/generation";
import type { ComposerOptions, IdentityReference } from "../../../types/api";
import { enhancementTypeFields } from "../domain/presentation";
import type { StudioFormEvent } from "../state/studioFormReducer";
import type { ComposerTextParams } from "../text";

export interface UseStyleReferencesInputs {
  c: (key: string, params?: ComposerTextParams) => string;
  dispatchForm: ActionDispatch<[event: StudioFormEvent]>;
  options: ComposerOptions | null;
  setStyleReferenceEnabled: Dispatch<SetStateAction<boolean>>;
  setStyleReferenceUploadBusy: Dispatch<SetStateAction<boolean>>;
  setStyleReferenceUploadError: Dispatch<SetStateAction<string | null>>;
  setStyleReferences: Dispatch<SetStateAction<IdentityReference[]>>;
  setSubmitError: Dispatch<SetStateAction<string | null>>;
  setTouched: Dispatch<SetStateAction<Set<GenerationField>>>;
  setUnavailableStyleReferenceIds: Dispatch<SetStateAction<ReadonlySet<string>>>;
  setVisualGuidanceSource: Dispatch<SetStateAction<VisualGuidanceSource>>;
  styleReferenceAvailable: boolean;
  styleReferenceCapability: { available: boolean; min_images: number; max_images: number; max_upload_bytes: number; } | undefined;
  styleReferenceCompatiblePaths: Set<string>;
  styleReferenceEnabled: boolean;
  styleReferenceGuidanceRestoreRef: RefObject<VisualGuidanceSource | null>;
  styleReferenceRestoreRef: RefObject<Partial<GenerationFormValues> | null>;
  styleReferences: IdentityReference[];
  /** What the model's Style Reference mode fixes for the base render. */
  styleSettings: { workflow?: string; steps?: number; cfg?: number };
  values: GenerationFormValues;
  visualGuidanceSource: VisualGuidanceSource;
}

/** Style Reference mode, uploads, preview availability, removal, and ordering. */
export function useStyleReferences({
  c,
  dispatchForm,
  options,
  setStyleReferenceEnabled,
  setStyleReferenceUploadBusy,
  setStyleReferenceUploadError,
  setStyleReferences,
  setSubmitError,
  setTouched,
  setUnavailableStyleReferenceIds,
  setVisualGuidanceSource,
  styleReferenceAvailable,
  styleReferenceCapability,
  styleReferenceCompatiblePaths,
  styleReferenceEnabled,
  styleReferenceGuidanceRestoreRef,
  styleReferenceRestoreRef,
  styleReferences,
  styleSettings,
  values,
  visualGuidanceSource,
}: UseStyleReferencesInputs) {
  // Dropped files upload one after another through one render's closure;
  // duplicate and limit checks must see the latest list.
  const latestStyleReferencesRef = useRef(styleReferences);
  latestStyleReferencesRef.current = styleReferences;

  const setStyleReferenceMode = useCallback(
    (enabled: boolean) => {
      if (enabled) {
        if (!styleReferenceAvailable) {
          setStyleReferenceUploadError(
            c("Style Reference is unavailable on this worker."),
          );
          return;
        }
        styleReferenceRestoreRef.current = {
          workflow: values.workflow,
          steps: values.steps,
          cfg: values.cfg,
          negativeGuidanceStrength: values.negativeGuidanceStrength,
          visualRelayMode: values.visualRelayMode,
          loras: values.loras,
          enhancementPreset: values.enhancementPreset,
          enhancementRevision: values.enhancementRevision,
          tiledRedrawEnabled: values.tiledRedrawEnabled,
          colorMatchEnabled: values.colorMatchEnabled,
        };
        styleReferenceGuidanceRestoreRef.current = visualGuidanceSource;
        dispatchForm({
          type: "patch-fields",
          values: {
            workflow: styleSettings.workflow ?? values.workflow,
            steps: styleSettings.steps !== undefined ? String(styleSettings.steps) : values.steps,
            cfg: styleSettings.cfg !== undefined ? String(styleSettings.cfg) : values.cfg,
            negativeGuidanceStrength: "0",
            visualRelayMode: "off",
            loras: values.loras.filter(({ name }) =>
              styleReferenceCompatiblePaths.has(name)
            ),
            ...(values.tiledRedrawEnabled
              ? enhancementTypeFields(options?.enhancement.presets ?? [], {
                  ...values, tiledRedrawEnabled: false, colorMatchEnabled: false,
                })
              : {}),
            tiledRedrawEnabled: false,
            colorMatchEnabled: false,
          },
        });
        setVisualGuidanceSource("off");
      } else {
        if (styleReferenceRestoreRef.current) {
          dispatchForm({
            type: "patch-fields",
            values: styleReferenceRestoreRef.current,
          });
        }
        if (styleReferenceGuidanceRestoreRef.current !== null) {
          setVisualGuidanceSource(
            styleReferenceGuidanceRestoreRef.current,
          );
        }
        styleReferenceRestoreRef.current = null;
        styleReferenceGuidanceRestoreRef.current = null;
      }
      setStyleReferenceEnabled(enabled);
      setStyleReferenceUploadError(null);
      setSubmitError(null);
    },
    [
      c,
      options?.enhancement.presets,
      styleReferenceAvailable,
      styleReferenceCompatiblePaths,
      values,
      visualGuidanceSource,
    ],
  );

  const uploadStyleReference = async (
    event: ChangeEvent<HTMLInputElement>,
    replaceIndex?: number,
  ) => {
    const file = event.currentTarget.files?.[0];
    event.currentTarget.value = "";
    if (!file) return;
    if (!styleReferenceCapability?.available) {
      setStyleReferenceUploadError(
        c("Style Reference is unavailable on this worker."),
      );
      return;
    }
    if (!options?.limits.image_upload_types.includes(file.type)) {
      setStyleReferenceUploadError(
        c("Choose an image in one of these formats: {types}.", {
          types: imageTypeNames(options?.limits.image_upload_types ?? []),
        }),
      );
      return;
    }
    if (file.size > styleReferenceCapability.max_upload_bytes) {
      setStyleReferenceUploadError(
        c("Image must be at most {size}.", {
          size: formatBytes(styleReferenceCapability.max_upload_bytes),
        }),
      );
      return;
    }
    const maxImages = styleReferenceCapability.max_images;
    if (replaceIndex === undefined && latestStyleReferencesRef.current.length >= maxImages) {
      setStyleReferenceUploadError(
        c("Style Reference accepts at most {count} images.", { count: maxImages }),
      );
      return;
    }
    setStyleReferenceUploadBusy(true);
    setStyleReferenceUploadError(null);
    try {
      const response = await api.uploadReferenceImage(file);
      const duplicate = latestStyleReferencesRef.current.some(
        (reference, index) =>
          index !== replaceIndex &&
          reference.id === response.reference.id,
      );
      if (duplicate) {
        setStyleReferenceUploadError(
          c("Choose a different second reference image."),
        );
        return;
      }
      setStyleReferences((current) => {
        if (replaceIndex === undefined) {
          return [...current, response.reference].slice(0, 2);
        }
        return current.map((reference, index) =>
          index === replaceIndex ? response.reference : reference
        );
      });
      if (!styleReferenceEnabled) {
        setStyleReferenceMode(true);
      }
      setTouched((current) => {
        const next = new Set(current);
        next.delete("styleReference");
        return next;
      });
    } catch (error) {
      setStyleReferenceUploadError(errorMessage(error));
    } finally {
      setStyleReferenceUploadBusy(false);
    }
  };

  const removeStyleReference = (index: number) => {
    setStyleReferences((current) =>
      current.filter((_reference, candidate) => candidate !== index)
    );
    setStyleReferenceUploadError(null);
    setSubmitError(null);
  };

  const setStyleReferencePreviewAvailable = useCallback(
    (referenceId: string, available: boolean) => {
      setUnavailableStyleReferenceIds((current) => {
        const unavailable = current.has(referenceId);
        if (
          (available && !unavailable) ||
          (!available && unavailable)
        ) {
          return current;
        }
        const next = new Set(current);
        if (available) {
          next.delete(referenceId);
        } else {
          next.add(referenceId);
        }
        return next;
      });
    },
    [],
  );

  const swapStyleReferences = () => {
    setStyleReferences((current) =>
      current.length === 2 ? [current[1], current[0]] : current
    );
    setSubmitError(null);
  };

  return {
    removeStyleReference,
    setStyleReferenceMode,
    setStyleReferencePreviewAvailable,
    swapStyleReferences,
    uploadStyleReference,
  };
}
