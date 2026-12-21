import {
  type ActionDispatch,
  type Dispatch,
  type RefObject,
  type SetStateAction,
  useCallback,
} from "react";
import type { GenerationFormValues, VisualGuidanceSource } from "../../../lib/generation";
import type { PerformanceMode, VariationMode } from "../../../types/api";
import type { StudioFormEvent } from "../state/studioFormReducer";

export interface UseSamplingModesInputs {
  dispatchForm: ActionDispatch<[event: StudioFormEvent]>;
  setSubmitError: Dispatch<SetStateAction<string | null>>;
  setVisualGuidanceSource: Dispatch<SetStateAction<VisualGuidanceSource>>;
  standardSamplingRef: RefObject<{ steps: string; cfg: string; sampler: string; scheduler: string; }>;
  values: GenerationFormValues;
}

/** Performance and variation mode selection, restoring standard sampling settings. */
export function useSamplingModes({
  dispatchForm,
  setSubmitError,
  setVisualGuidanceSource,
  standardSamplingRef,
  values,
}: UseSamplingModesInputs) {
  const restoreStandardModes = useCallback(() => {
    dispatchForm({
      type: "patch-fields",
      values: {
        performanceMode: "standard",
        variationMode: "stable",
        ...standardSamplingRef.current,
      },
    });
    setSubmitError(null);
  }, []);

  const selectPerformanceMode = useCallback(
    (mode: PerformanceMode) => {
      if (
        mode === "fast" &&
        values.performanceMode === "standard" &&
        values.variationMode === "stable"
      ) {
        standardSamplingRef.current = {
          steps: values.steps,
          cfg: values.cfg,
          sampler: values.sampler,
          scheduler: values.scheduler,
        };
      }
      dispatchForm({
        type: "patch-fields",
        values: mode === "fast"
          ? {
              performanceMode: "fast",
              variationMode: "stable",
              steps: "4",
              cfg: "1",
              sampler: "euler",
              scheduler: "simple",
              negativeGuidanceStrength: "0",
              visualRelayMode: "off",
            }
          : {
              performanceMode: "standard",
              ...(values.performanceMode === "fast"
                ? standardSamplingRef.current
                : {}),
            },
      });
      if (mode === "fast") {
        setVisualGuidanceSource("off");
      }
      setSubmitError(null);
    },
    [
      values.cfg,
      values.performanceMode,
      values.sampler,
      values.scheduler,
      values.steps,
      values.variationMode,
    ],
  );

  const selectVariationMode = useCallback(
    (mode: VariationMode) => {
      if (
        mode === "explore" &&
        values.performanceMode === "standard" &&
        values.variationMode === "stable"
      ) {
        standardSamplingRef.current = {
          steps: values.steps,
          cfg: values.cfg,
          sampler: values.sampler,
          scheduler: values.scheduler,
        };
      }
      dispatchForm({
        type: "patch-fields",
        values: mode === "explore"
          ? {
              performanceMode: "standard",
              variationMode: "explore",
              steps: "8",
              cfg: "1",
              sampler: "euler",
              scheduler: "simple",
              negativeGuidanceStrength: "0",
              visualRelayMode: "off",
              loras: [],
            }
          : {
              variationMode: "stable",
              ...(values.variationMode === "explore"
                ? standardSamplingRef.current
                : {}),
            },
      });
      if (mode === "explore") {
        setVisualGuidanceSource("off");
      }
      setSubmitError(null);
    },
    [
      values.cfg,
      values.performanceMode,
      values.sampler,
      values.scheduler,
      values.steps,
      values.variationMode,
    ],
  );

  return {
    restoreStandardModes,
    selectPerformanceMode,
    selectVariationMode,
  };
}
