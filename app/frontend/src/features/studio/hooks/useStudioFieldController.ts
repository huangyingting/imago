import {
  type ActionDispatch,
  type Dispatch,
  type RefObject,
  type SetStateAction,
  useCallback,
  useEffect,
} from "react";

import {
  compatibleDecodeVae,
  composerWorkflow,
  lorasCarryOver,
  modelPresetFields,
  offersFinishStage,
  referenceMode,
  refinePresetFields,
  type GenerationFormValues,
  type VisualGuidanceSource,
} from "../../../lib/generation";
import type {
  ComposerOptions,
  GenerationDefaults,
  IdentityReference,
  LoraSelection,
  ModelBackend,
  SizePresetOption,
} from "../../../types/api";
import type { LocalizedLoraItem } from "../conditioning/catalog";
import { selectCharacterInStack } from "../conditioning/stack";
import { applyModelPreset } from "../domain/modelPresets";
import {
  NEGATIVE_PROMPT_SUGGESTION,
  enhancementTypeFields,
  remapFraming,
  sizeKey,
} from "../domain/presentation";
import type { StudioFormEvent } from "../state/studioFormReducer";
import type { ComposerTextParams } from "../text";
import type { StandardSamplingSnapshot } from "./useStudioConfiguration";

export interface UseStudioFieldControllerOptions {
  c: (key: string, params?: ComposerTextParams) => string;
  options: ComposerOptions | null;
  defaults: GenerationDefaults | null;
  selectedBackend: ModelBackend | undefined;
  values: GenerationFormValues;
  overrides: Partial<GenerationFormValues>;
  latestValuesRef: RefObject<GenerationFormValues>;
  standardSamplingRef: RefObject<StandardSamplingSnapshot>;
  formRef: RefObject<HTMLFormElement | null>;
  sizes: SizePresetOption[];
  deploymentSizes: SizePresetOption[];
  characterItems: LocalizedLoraItem[];
  characterPaths: Set<string>;
  dispatchForm: ActionDispatch<[event: StudioFormEvent]>;
  setSubmitError: Dispatch<SetStateAction<string | null>>;
  setStyleReferenceEnabled: Dispatch<SetStateAction<boolean>>;
  setVisualGuidanceSource: Dispatch<SetStateAction<VisualGuidanceSource>>;
  setStructureReference: Dispatch<SetStateAction<IdentityReference | null>>;
}

/**
 * Owns field updates that carry cross-field domain rules: backend switching,
 * workflow preset switching, framing presets, model presets, LoRA stacks, and
 * negative-prompt suggestions.
 */
export function useStudioFieldController({
  c,
  options,
  defaults,
  selectedBackend,
  values,
  overrides,
  latestValuesRef,
  standardSamplingRef,
  formRef,
  sizes,
  deploymentSizes,
  characterItems,
  characterPaths,
  dispatchForm,
  setSubmitError,
  setStyleReferenceEnabled,
  setVisualGuidanceSource,
  setStructureReference,
}: UseStudioFieldControllerOptions) {
  const setField = useCallback(
    <K extends keyof GenerationFormValues>(
      field: K,
      value: GenerationFormValues[K],
    ) => {
      const nextBackend =
        typeof value === "string" ? options?.model_backends[value] : undefined;
      // Unknown models (list not loaded yet) keep their current settings.
      const backendId = (model: string) =>
        options?.model_backends[model]?.id ?? "";
      const backendChanged =
        typeof value === "string" &&
        backendId(value) !== backendId(latestValuesRef.current.model);
      if (field === "model" && typeof value === "string" && backendChanged) {
        const prevBackend =
          options?.model_backends[latestValuesRef.current.model];
        const withoutCfg = nextBackend
          ? !nextBackend.guidance_modes.includes("cfg")
          : false;
        const nextSizes = nextBackend?.sizes ?? deploymentSizes;
        const remapped = remapFraming(
          latestValuesRef.current,
          sizes,
          nextSizes,
        );
        const multiple = nextBackend?.resolution.multiple ?? 8;
        const snap = (dim: string) => {
          const n = Number(dim);
          if (!Number.isFinite(n) || n <= 0) return dim;
          return String(Math.max(multiple, Math.round(n / multiple) * multiple));
        };
        const sameLoraFamily = lorasCarryOver(prevBackend, nextBackend);
        // Keep the current or default decode VAE where the new model lists
        // it, else take the model's first.
        const nextDecodeVae =
          compatibleDecodeVae(
            nextBackend,
            latestValuesRef.current.decodeVae,
            defaults?.params.decode_vae,
          ) || (nextBackend?.decode_vaes[0] ?? "");
        dispatchForm({
          type: "patch-fields",
          values: {
            model: value,
            width: snap(remapped.width),
            height: snap(remapped.height),
            // Each model's sampling presets come from the service.
            ...(nextBackend ? modelPresetFields(nextBackend) : {}),
            workflow: "standard",
            ...(latestValuesRef.current.editMode &&
            !referenceMode(nextBackend, latestValuesRef.current.editMode)
              ? {
                  editMode: "",
                  editSource: "",
                  editReferences: [],
                  editMask: "",
                  editResolution: "",
                  editUseSourceSize: false,
                }
              : {}),
            ...(sameLoraFamily ? {} : { loras: [] }),
            // Refine LoRAs follow the main model when Refine reuses it.
            ...(sameLoraFamily || latestValuesRef.current.tiledRedrawModel
              ? {}
              : { tiledRedrawLoras: [] }),
            decodeVae: nextDecodeVae,
            negativeGuidanceStrength: "0",
            visualRelayMode: "off",
            ...(() => {
              const currentNeg = latestValuesRef.current.negativePrompt.trim();
              const targetDefaultNeg =
                nextBackend?.default_negative_prompt ?? "";
              const isPrevBuiltInNeg = Boolean(
                currentNeg &&
                  (currentNeg === prevBackend?.default_negative_prompt?.trim() ||
                    prevBackend?.model_presets?.some(
                      (preset) => preset.negative_prompt?.trim() === currentNeg,
                    )),
              );
              if (withoutCfg) return { negativePrompt: "" };
              if (targetDefaultNeg) {
                if (
                  !currentNeg ||
                  currentNeg === NEGATIVE_PROMPT_SUGGESTION ||
                  currentNeg === c(NEGATIVE_PROMPT_SUGGESTION) ||
                  isPrevBuiltInNeg
                ) {
                  return { negativePrompt: targetDefaultNeg };
                }
                return {};
              }
              if (isPrevBuiltInNeg) {
                return { negativePrompt: "" };
              }
              return {};
            })(),
            ...(latestValuesRef.current.tiledRedrawEnabled &&
            !latestValuesRef.current.tiledRedrawModel &&
            !offersFinishStage(nextBackend, "tiled-redraw")
              ? {
                  tiledRedrawEnabled: false,
                  colorMatchEnabled: false,
                  ...enhancementTypeFields(options?.enhancement.presets ?? [], {
                    ...latestValuesRef.current,
                    tiledRedrawEnabled: false,
                    colorMatchEnabled: false,
                  }),
                }
              : latestValuesRef.current.tiledRedrawEnabled &&
                  !latestValuesRef.current.tiledRedrawModel &&
                  nextBackend?.refine_defaults
                ? refinePresetFields(
                    nextBackend,
                    latestValuesRef.current.width,
                    latestValuesRef.current.height,
                  )
                : {}),
          },
        });
        setStyleReferenceEnabled(false);
        setVisualGuidanceSource("off");
        setStructureReference(null);
      } else if (field === "workflow" && typeof value === "string") {
        const current = latestValuesRef.current;
        const leaving = composerWorkflow(selectedBackend, current.workflow);
        const workflow = composerWorkflow(selectedBackend, value);
        // A fixed workflow is a complete sampling program: remember the
        // sampling it replaces and restore it when the user leaves.
        if (workflow?.fixed_steps && !leaving?.fixed_steps) {
          standardSamplingRef.current = {
            steps: current.steps,
            cfg: current.cfg,
            sampler: current.sampler,
            scheduler: current.scheduler,
            promptAdherenceStrength: current.promptAdherenceStrength,
          };
        }
        dispatchForm({
          type: "patch-fields",
          values: {
            [field]: value,
            ...(leaving?.fixed_steps && !workflow?.fixed_steps
              ? standardSamplingRef.current
              : workflow
                ? {
                    // Workflow presets come from the service.
                    ...(workflow.steps != null
                      ? { steps: String(workflow.steps) }
                      : {}),
                    ...(workflow.sampler
                      ? {
                          sampler:
                            workflow.sampler as GenerationFormValues["sampler"],
                        }
                      : {}),
                    ...(workflow.scheduler
                      ? {
                          scheduler:
                            workflow.scheduler as GenerationFormValues["scheduler"],
                        }
                      : {}),
                    ...(workflow.cfg != null
                      ? { cfg: String(workflow.cfg) }
                      : {}),
                  }
                : {}),
            ...(workflow?.creative_adapters === false ? { loras: [] } : {}),
            ...(workflow?.unsupported?.includes("negative_guidance")
              ? { negativeGuidanceStrength: "0" }
              : {}),
            ...(workflow?.unsupported?.includes("prompt_adherence")
              ? { promptAdherenceStrength: "0" }
              : {}),
          },
        });
      } else {
        dispatchForm({ type: "patch-fields", values: { [field]: value } });
      }
      if (
        field === "model" &&
        latestValuesRef.current.editMode &&
        nextBackend &&
        !referenceMode(nextBackend, latestValuesRef.current.editMode)
      ) {
        setSubmitError(
          c(
            "The selected model does not support the current edit mode; edit inputs were cleared.",
          ),
        );
      } else {
        setSubmitError(null);
      }
    },
    [
      c,
      defaults?.params.decode_vae,
      deploymentSizes,
      dispatchForm,
      latestValuesRef,
      options?.enhancement.presets,
      options?.model_backends,
      selectedBackend,
      setStructureReference,
      setStyleReferenceEnabled,
      setSubmitError,
      setVisualGuidanceSource,
      sizes,
      standardSamplingRef,
    ],
  );

  const prefillNegativePrompt = useCallback(() => {
    if (
      defaults &&
      !values.negativePrompt &&
      overrides.negativePrompt === undefined &&
      !selectedBackend?.default_negative_prompt
    ) {
      setField("negativePrompt", c(NEGATIVE_PROMPT_SUGGESTION));
    }
  }, [
    defaults,
    overrides.negativePrompt,
    values.negativePrompt,
    selectedBackend,
    setField,
    c,
  ]);

  useEffect(() => {
    if (
      formRef.current?.querySelector("#negative-prompt") ===
      document.activeElement
    ) {
      prefillNegativePrompt();
    }
  }, [formRef, prefillNegativePrompt]);

  const selectSize = (key: string) => {
    const preset = sizes.find(
      (option) => sizeKey(option.width, option.height) === key,
    );
    if (!preset) return;
    dispatchForm({
      type: "patch-fields",
      values: {
        width: String(preset.width),
        height: String(preset.height),
      },
    });
    setSubmitError(null);
  };

  const selectModelPreset = (presetId: string) => {
    if (!selectedBackend) return;
    const preset = selectedBackend.model_presets?.find(
      (entry) => entry.id === presetId,
    );
    if (!preset) return;
    const current = latestValuesRef.current;
    const leaving = composerWorkflow(selectedBackend, current.workflow);
    const targetWorkflow = preset.workflow
      ? composerWorkflow(selectedBackend, preset.workflow)
      : leaving;
    if (targetWorkflow?.fixed_steps && !leaving?.fixed_steps) {
      standardSamplingRef.current = {
        steps: current.steps,
        cfg: current.cfg,
        sampler: current.sampler,
        scheduler: current.scheduler,
        promptAdherenceStrength: current.promptAdherenceStrength,
      };
    }
    const next = applyModelPreset(
      current,
      preset,
      selectedBackend,
      options,
      sizes,
    );
    dispatchForm({ type: "replace-values", values: next });
    setSubmitError(null);
  };

  const setLoras = (update: (stack: LoraSelection[]) => LoraSelection[]) => {
    const loras = update(values.loras);
    dispatchForm({
      type: "patch-fields",
      values: {
        loras,
        // Adding LoRAs leaves a workflow that runs without them.
        ...(loras.length > 0 &&
        composerWorkflow(selectedBackend, values.workflow)
          ?.creative_adapters === false
          ? {
              workflow: "standard",
              ...standardSamplingRef.current,
            }
          : {}),
      },
    });
    setSubmitError(null);
  };

  const setLoraTriggers = (
    path: string,
    triggers: string[],
    triggerDisabled = false,
  ) => {
    setLoras((current) =>
      current.map((entry) =>
        entry.name === path
          ? {
              ...entry,
              triggers,
              ...(triggerDisabled
                ? { trigger_disabled: true }
                : { trigger_disabled: undefined }),
            }
          : entry,
      ),
    );
  };

  const setCharacter = (path: string) => {
    const selected = characterItems.find((item) => item.path === path);
    setLoras((current) =>
      selectCharacterInStack(current, selected, characterPaths),
    );
  };

  return {
    setField,
    prefillNegativePrompt,
    selectSize,
    selectModelPreset,
    setLoras,
    setLoraTriggers,
    setCharacter,
  };
}
