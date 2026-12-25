import { useEffect, useRef, type Dispatch, type RefObject, type SetStateAction } from "react";
import type { ActiveVisualGuidanceSource, GenerationFormValues, VisualGuidanceSource } from "../../../lib/generation";
import type {
  ComposerChoiceOption,
  ComposerOptions,
  IdentityReference,
  Recipe,
  StudioWorkflowDefinition,
  VisualRelayMode,
} from "../../../types/api";
import type { GuidanceCanvasMode } from "../components/GuidanceCanvas";
import {
  enhancementTypeFields,
  isActiveVisualRelayMode,
  recipeWorkflowId,
} from "../domain/presentation";
import type { RecipeDialogs } from "./useRecipeDialogs";
import type { StudioForm } from "./studioForm";

interface ModeDraft {
  values: GenerationFormValues;
  selectedRecipeId: string;
  styleReferenceEnabled: boolean;
  visualGuidanceSource: VisualGuidanceSource;
}

export interface UseGuidanceWorkflowsInputs {
  form: StudioForm;
  /** The recipe dialogs' shared state (``useRecipeDialogs``). */
  dialogs: RecipeDialogs;
  activeWorkflow: StudioWorkflowDefinition | null;
  applyRecipe: (recipeId: string, restoreFocus?: boolean) => void;
  defaultRecipeId: string;
  /** Set by applyRecipe for visual-guidance recipes; consumed after render. */
  guidanceAfterRenderRef: RefObject<boolean>;
  generatedVisualRelayModes: ComposerChoiceOption<VisualRelayMode>[];
  lastVisualGuidanceSourceRef: RefObject<ActiveVisualGuidanceSource>;
  lastVisualRelayModeRef: RefObject<VisualRelayMode>;
  preferredVisualRelayMode: () => Exclude<VisualRelayMode, "off"> | null;
  recipes: Recipe[];
  selectedRecipeId: string;
  setSelectedRecipeId: Dispatch<SetStateAction<string>>;
  setStructureUploadError: Dispatch<SetStateAction<string | null>>;
  setStyleReferenceEnabled: Dispatch<SetStateAction<boolean>>;
  setStyleReferenceMode: (enabled: boolean) => void;
  setStyleReferenceUploadError: Dispatch<SetStateAction<string | null>>;
  setVisualGuidanceSource: Dispatch<SetStateAction<VisualGuidanceSource>>;
  /** Absent until the composer options load. */
  structureControlCapability: ComposerOptions["structure_control"] | undefined;
  structureControlSourceAvailable: boolean;
  structureReference: IdentityReference | null;
  studioWorkflows: StudioWorkflowDefinition[];
  styleReferenceAvailable: boolean;
  styleReferenceEnabled: boolean;
  styleReferenceGuidanceRestoreRef: RefObject<VisualGuidanceSource | null>;
  styleReferenceRestoreRef: RefObject<Partial<GenerationFormValues> | null>;
  visualGuidanceSource: VisualGuidanceSource;
  visualRelayModes: ComposerChoiceOption<VisualRelayMode>[];
}

/** Studio creation-mode switching with zero-modal per-mode draft preservation. */
export function useGuidanceWorkflows({
  form,
  dialogs,
  activeWorkflow,
  applyRecipe,
  defaultRecipeId,
  guidanceAfterRenderRef,
  generatedVisualRelayModes,
  lastVisualGuidanceSourceRef,
  lastVisualRelayModeRef,
  preferredVisualRelayMode,
  recipes,
  selectedRecipeId,
  setSelectedRecipeId,
  setStructureUploadError,
  setStyleReferenceEnabled,
  setStyleReferenceMode,
  setStyleReferenceUploadError,
  setVisualGuidanceSource,
  structureControlCapability,
  structureControlSourceAvailable,
  structureReference,
  studioWorkflows,
  styleReferenceAvailable,
  styleReferenceEnabled,
  styleReferenceGuidanceRestoreRef,
  styleReferenceRestoreRef,
  visualGuidanceSource,
  visualRelayModes,
}: UseGuidanceWorkflowsInputs) {
  const {
    dispatchForm,
    latestValuesRef,
    options,
    setField,
    setSubmitError,
    values,
  } = form;
  const { setRecipeMenuOpen } = dialogs;
  const promptAdherenceRestoreRef = useRef<string | null>(null);
  const modeDraftsRef = useRef<Map<string, ModeDraft>>(new Map());

  const preferredGuidanceMode = (): GuidanceCanvasMode =>
    structureReference && structureControlCapability?.available
      ? "depth"
      : lastVisualGuidanceSourceRef.current === "reference" && structureControlCapability?.available
        ? "depth"
        : styleReferenceAvailable
          ? "style"
          : visualRelayModes.some(isActiveVisualRelayMode)
            ? "relay"
            : structureControlCapability?.available
              ? "depth"
              : "style";

  const selectStudioWorkflow = (workflowId: string) => {
    if (workflowId === activeWorkflow?.id) return;
    setRecipeMenuOpen(false);

    // Remember the working state of the mode being left so returning restores
    // tweaks seamlessly without interrupting the user with a confirmation modal.
    if (activeWorkflow?.id) {
      modeDraftsRef.current.set(activeWorkflow.id, {
        values: latestValuesRef.current,
        selectedRecipeId,
        styleReferenceEnabled,
        visualGuidanceSource,
      });
    }

    const savedDraft = modeDraftsRef.current.get(workflowId);
    if (savedDraft) {
      styleReferenceRestoreRef.current = null;
      styleReferenceGuidanceRestoreRef.current = null;
      promptAdherenceRestoreRef.current = null;
      const restoredValues: GenerationFormValues = {
        ...savedDraft.values,
        prompt: latestValuesRef.current.prompt,
      };
      const recipeStillExists =
        Boolean(savedDraft.selectedRecipeId) &&
        recipes.some((recipe) => recipe.id === savedDraft.selectedRecipeId);
      setSelectedRecipeId(recipeStillExists ? savedDraft.selectedRecipeId : "");
      setStyleReferenceEnabled(savedDraft.styleReferenceEnabled);
      setVisualGuidanceSource(savedDraft.visualGuidanceSource);
      if (savedDraft.visualGuidanceSource !== "off") {
        lastVisualGuidanceSourceRef.current = savedDraft.visualGuidanceSource;
      }
      if (restoredValues.visualRelayMode !== "off") {
        lastVisualRelayModeRef.current = restoredValues.visualRelayMode;
      }
      dispatchForm({ type: "replace-values", values: restoredValues });
      setSubmitError(null);
      return;
    }

    const target = studioWorkflows.find((wf) => wf.id === workflowId);
    const fallbackWorkflowId = studioWorkflows[0]?.id ?? "text-to-image";
    const matchingRecipes = recipes.filter(
      (recipe) => recipeWorkflowId(recipe, fallbackWorkflowId) === workflowId,
    );
    const preferredRecipe =
      matchingRecipes.find((recipe) => recipe.id === defaultRecipeId) ??
      matchingRecipes[0] ??
      null;

    if (preferredRecipe) {
      applyRecipe(preferredRecipe.id, false);
      return;
    }

    // No saved recipe exists for this mode yet: detach from the previous
    // mode's recipe so switching never marks another mode's recipe as modified.
    setSelectedRecipeId("");

    const currentModel = latestValuesRef.current.model;
    const needsModelSwitch = Boolean(
      target && target.models.length > 0 && !target.models.includes(currentModel),
    );
    if (needsModelSwitch && target) {
      // The Style Reference snapshot belongs to the previous model; restoring
      // it when guidance turns off below would overwrite the new model's presets.
      styleReferenceRestoreRef.current = null;
      styleReferenceGuidanceRestoreRef.current = null;
      promptAdherenceRestoreRef.current = null;
      setField("model", target.models[0]);
    }
    if (target?.canvas === "prompt") {
      applyGuidanceMode("off");
      dispatchForm({
        type: "patch-fields",
        values: {
          editMode: "",
          ...(activeWorkflow?.forces_png ? { outputFormat: "jpg" as const } : {}),
        },
      });
    } else if (target?.edit_mode) {
      applyGuidanceMode("off");
      const editMode = target.edit_mode;
      // Clean starter defaults for edit/cutout: do not inherit heavy 4K upscaling from T2I recipes.
      const stages = {
        tiledRedrawEnabled: false,
        colorMatchEnabled: false,
        seedvr2Enabled: false,
        blendEnabled: false,
        modelUpscaleEnabled: false,
      };
      dispatchForm({
        type: "patch-fields",
        values: {
          editMode,
          visualRelayMode: "off",
          editUseSourceSize: true,
          ...(options && {
            editResolution: String(options.limits.reference_resolution.default),
            outputFormat: target.forces_png
              ? options.limits.alpha_output_format
              : "jpg",
          }),
          ...stages,
          ...enhancementTypeFields(options?.enhancement.presets ?? [], {
            ...latestValuesRef.current,
            ...stages,
          }),
          negativePrompt: "",
          // A workflow without finishing hides those controls; none may run unseen.
          ...(!target.supports_finishing
            ? {
                finalCleanup: false,
                restorationMode: "off" as const,
                tonalBalance: false,
                dlss5Enabled: false,
              }
            : {}),
        },
      });
    } else if (target?.canvas === "guidance-references") {
      dispatchForm({
        type: "patch-fields",
        values: {
          editMode: "",
          ...(activeWorkflow?.forces_png ? { outputFormat: "jpg" as const } : {}),
        },
      });
      if (needsModelSwitch) {
        // applyGuidanceMode snapshots the form for restoring later; wait
        // until the new model's values have rendered.
        guidanceAfterRenderRef.current = true;
      } else {
        applyGuidanceMode(preferredGuidanceMode());
      }
    }
    setSubmitError(null);
  };

  const guidanceCanvasMode: GuidanceCanvasMode = styleReferenceEnabled
    ? "style"
    : visualGuidanceSource === "reference"
      ? "depth"
      : "relay";

  // Single state transition for all visual guidance modes (off | style | depth | relay).
  const applyGuidanceMode = (nextMode: "off" | GuidanceCanvasMode) => {
    setStructureUploadError(null);
    setStyleReferenceUploadError(null);
    setSubmitError(null);

    // Re-entering Style Reference would re-snapshot its own forced values
    // (8 steps, CFG 1, filtered LoRAs) over the settings to restore.
    if (nextMode === "style" && styleReferenceEnabled) return;

    if (nextMode === "off") {
      if (visualGuidanceSource !== "off") {
        lastVisualGuidanceSourceRef.current = visualGuidanceSource;
      }
      if (values.visualRelayMode !== "off") {
        lastVisualRelayModeRef.current = values.visualRelayMode;
      }
      if (styleReferenceEnabled) {
        setStyleReferenceMode(false);
        promptAdherenceRestoreRef.current = null;
      }
      setVisualGuidanceSource("off");
      const restorePromptAdherence = promptAdherenceRestoreRef.current;
      promptAdherenceRestoreRef.current = null;
      dispatchForm({
        type: "patch-fields",
        values: {
          visualRelayMode: "off",
          ...(restorePromptAdherence !== null
            ? { promptAdherenceStrength: restorePromptAdherence }
            : {}),
        },
      });
      return;
    }

    const restoreSuspendedLoras: Partial<GenerationFormValues> =
      styleReferenceEnabled && styleReferenceRestoreRef.current
        ? { loras: styleReferenceRestoreRef.current.loras }
        : {};
    if (nextMode !== "style" && styleReferenceEnabled) {
      if (
        promptAdherenceRestoreRef.current === null &&
        styleReferenceRestoreRef.current?.promptAdherenceStrength !== undefined
      ) {
        promptAdherenceRestoreRef.current =
          styleReferenceRestoreRef.current.promptAdherenceStrength;
      }
      styleReferenceRestoreRef.current = null;
      styleReferenceGuidanceRestoreRef.current = null;
    } else if (
      nextMode !== "style" &&
      promptAdherenceRestoreRef.current === null &&
      Number(latestValuesRef.current.promptAdherenceStrength) > 0
    ) {
      promptAdherenceRestoreRef.current =
        latestValuesRef.current.promptAdherenceStrength;
    }

    const clearConflicting = latestValuesRef.current.tiledRedrawEnabled ||
      Number(latestValuesRef.current.negativeGuidanceStrength) > 0 ||
      Number(latestValuesRef.current.promptAdherenceStrength) > 0;
    const conflictPatch: Partial<GenerationFormValues> = clearConflicting
      ? {
          tiledRedrawEnabled: false,
          colorMatchEnabled: false,
          negativeGuidanceStrength: "0",
          promptAdherenceStrength: "0",
          ...enhancementTypeFields(options?.enhancement.presets ?? [], {
            ...latestValuesRef.current,
            tiledRedrawEnabled: false,
            colorMatchEnabled: false,
          }),
        }
      : {};

    if (nextMode === "style") {
      if (visualGuidanceSource !== "off") {
        lastVisualGuidanceSourceRef.current = visualGuidanceSource;
      }
      setVisualGuidanceSource("off");
      dispatchForm({
        type: "patch-fields",
        values: { ...conflictPatch, visualRelayMode: "off" },
      });
      setStyleReferenceMode(true);
    } else if (nextMode === "depth") {
      setStyleReferenceEnabled(false);
      const compatibleModel = !structureControlSourceAvailable
        ? structureControlCapability?.compatible_models[0]
        : undefined;
      if (compatibleModel) {
        setField("model", compatibleModel);
      }
      lastVisualGuidanceSourceRef.current = "reference";
      setVisualGuidanceSource("reference");
      dispatchForm({
        type: "patch-fields",
        values: { ...restoreSuspendedLoras, ...conflictPatch, visualRelayMode: "off" },
      });
    } else {
      setStyleReferenceEnabled(false);
      const activeRelayModes = visualRelayModes.filter(isActiveVisualRelayMode);
      const compatibleModel = generatedVisualRelayModes.length === 0
        ? activeRelayModes.find((m) => m.compatible_models?.length)?.compatible_models?.[0]
        : undefined;
      if (compatibleModel) {
        setField("model", compatibleModel);
      }
      lastVisualGuidanceSourceRef.current = "generated";
      setVisualGuidanceSource("generated");
      const modeId = preferredVisualRelayMode() ?? activeRelayModes[0]?.id ?? "off";
      lastVisualRelayModeRef.current = modeId;
      dispatchForm({
        type: "patch-fields",
        values: { ...restoreSuspendedLoras, ...conflictPatch, visualRelayMode: modeId },
      });
    }
  };

  useEffect(() => {
    if (!guidanceAfterRenderRef.current) return;
    guidanceAfterRenderRef.current = false;
    if (activeWorkflow?.canvas !== "guidance-references") {
      applyGuidanceMode(preferredGuidanceMode());
    }
  });

  return {
    applyGuidanceMode,
    guidanceCanvasMode,
    selectStudioWorkflow,
  };
}
