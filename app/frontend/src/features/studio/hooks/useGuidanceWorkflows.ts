import type { StudioFormEvent } from "../state/studioFormReducer";
import { useEffect, type ActionDispatch, type Dispatch, type RefObject, type SetStateAction } from "react";
import type { ActiveVisualGuidanceSource, GenerationFormValues, VisualGuidanceSource } from "../../../lib/generation";
import type {
  ComposerChoiceOption,
  ComposerOptions,
  IdentityReference,
  Recipe,
  StructureControlMode,
  StructureControlType,
  StudioWorkflowDefinition,
  VisualRelayMode,
} from "../../../types/api";
import type { GuidanceCanvasMode } from "../components/GuidanceCanvas";
import { enhancementTypeFields, isActiveVisualRelayMode } from "../domain/presentation";
import type { StudioWorkflowId } from "../domain/sections";
import type { RecipeConfirmation } from "../recipes/RecipeDialogs";

export interface UseGuidanceWorkflowsInputs {
  activeWorkflowId: StudioWorkflowId;
  applyRecipe: (recipeId: string, restoreFocus?: boolean) => void;
  defaultRecipeId: string;
  dispatchForm: ActionDispatch<[event: StudioFormEvent]>;
  /** Set by applyRecipe for visual-guidance recipes; consumed after render. */
  guidanceAfterRenderRef: RefObject<boolean>;
  hasUnsavedRecipeChanges: boolean;
  generatedVisualRelayModes: ComposerChoiceOption<"fast" | "fidelity">[];
  lastVisualGuidanceSourceRef: RefObject<ActiveVisualGuidanceSource>;
  lastVisualRelayModeRef: RefObject<"fast" | "fidelity">;
  latestValuesRef: RefObject<GenerationFormValues>;
  options: ComposerOptions | null;
  preferredVisualRelayMode: () => Exclude<VisualRelayMode, "off"> | null;
  recipes: Recipe[];
  setConfirmingRecipeAction: Dispatch<SetStateAction<RecipeConfirmation>>;
  setField: <K extends keyof GenerationFormValues>(field: K, value: GenerationFormValues[K]) => void;
  setPendingRecipeId: Dispatch<SetStateAction<string | null>>;
  setRecipeMenuOpen: Dispatch<SetStateAction<boolean>>;
  setSelectedRecipeId: Dispatch<SetStateAction<string>>;
  setStructureUploadError: Dispatch<SetStateAction<string | null>>;
  setStyleReferenceEnabled: Dispatch<SetStateAction<boolean>>;
  setStyleReferenceMode: (enabled: boolean) => void;
  setStyleReferenceUploadError: Dispatch<SetStateAction<string | null>>;
  setSubmitError: Dispatch<SetStateAction<string | null>>;
  setVisualGuidanceSource: Dispatch<SetStateAction<VisualGuidanceSource>>;
  structureControlCapability: { available: boolean; compatible_models: string[]; modes?: Array<ComposerChoiceOption<StructureControlMode> & { compatible_models: string[]; }>; types: Array<ComposerChoiceOption<StructureControlType>>; default_type: StructureControlType; default_mode?: StructureControlMode; default_strength: number; min_strength: number; max_strength: number; max_upload_bytes: number; } | undefined;
  structureControlSourceAvailable: boolean;
  structureReference: IdentityReference | null;
  studioWorkflows: StudioWorkflowDefinition[];
  styleReferenceAvailable: boolean;
  styleReferenceEnabled: boolean;
  styleReferenceGuidanceRestoreRef: RefObject<VisualGuidanceSource | null>;
  styleReferenceRestoreRef: RefObject<Partial<GenerationFormValues> | null>;
  values: GenerationFormValues;
  visualGuidanceSource: VisualGuidanceSource;
  visualRelayModes: ComposerChoiceOption<VisualRelayMode>[];
}

/** Studio workflow switching and visual-guidance mode changes, including recipe restoration. */
export function useGuidanceWorkflows({
  activeWorkflowId,
  applyRecipe,
  defaultRecipeId,
  dispatchForm,
  guidanceAfterRenderRef,
  hasUnsavedRecipeChanges,
  generatedVisualRelayModes,
  lastVisualGuidanceSourceRef,
  lastVisualRelayModeRef,
  latestValuesRef,
  options,
  preferredVisualRelayMode,
  recipes,
  setConfirmingRecipeAction,
  setField,
  setPendingRecipeId,
  setRecipeMenuOpen,
  setSelectedRecipeId,
  setStructureUploadError,
  setStyleReferenceEnabled,
  setStyleReferenceMode,
  setStyleReferenceUploadError,
  setSubmitError,
  setVisualGuidanceSource,
  structureControlCapability,
  structureControlSourceAvailable,
  structureReference,
  studioWorkflows,
  styleReferenceAvailable,
  styleReferenceEnabled,
  styleReferenceGuidanceRestoreRef,
  styleReferenceRestoreRef,
  values,
  visualGuidanceSource,
  visualRelayModes,
}: UseGuidanceWorkflowsInputs) {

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
    if (workflowId === activeWorkflowId) return;
    const target = studioWorkflows.find((wf) => wf.id === workflowId);
    const matchingRecipes = recipes.filter(
      (recipe) => (recipe.workflow ?? "text-to-image") === workflowId,
    );
    const preferredRecipe =
      matchingRecipes.find((recipe) => recipe.id === defaultRecipeId) ??
      matchingRecipes[0] ??
      null;

    if (preferredRecipe) {
      if (hasUnsavedRecipeChanges) {
        // Same confirmation as the recipe picker: keep, save, or discard
        // the unsaved changes before the workflow's recipe replaces them.
        setRecipeMenuOpen(false);
        setPendingRecipeId(preferredRecipe.id);
        setConfirmingRecipeAction("switch");
        return;
      }
      applyRecipe(preferredRecipe.id, false);
      return;
    }

    // No saved recipe exists for this workflow yet: detach from the previous
    // workflow's recipe so switching workflows never marks e.g. KREA2 as Modified.
    setSelectedRecipeId("");
    setRecipeMenuOpen(false);
    setConfirmingRecipeAction(null);
    setPendingRecipeId(null);

    const currentModel = latestValuesRef.current.model;
    const needsModelSwitch = Boolean(
      target && target.models.length > 0 && !target.models.includes(currentModel),
    );
    if (needsModelSwitch && target) {
      // The Style Reference snapshot belongs to the previous model; restoring
      // it when guidance turns off below would overwrite the new model's presets.
      styleReferenceRestoreRef.current = null;
      styleReferenceGuidanceRestoreRef.current = null;
      setField("model", target.models[0]);
    }
    if (workflowId === "text-to-image") {
      applyGuidanceMode("off");
      dispatchForm({
        type: "patch-fields",
        values: { editMode: "" },
      });
    } else if (workflowId === "image-edit" || workflowId === "remove-background") {
      applyGuidanceMode("off");
      const editMode = workflowId === "remove-background" ? "remove_background" : "instruction";
      dispatchForm({
        type: "patch-fields",
        values: {
          editMode,
          visualRelayMode: "off",
          editUseSourceSize: true,
          editResolution: "1024",
          outputFormat: "png",
          // Clean starter defaults for edit/cutout: do not inherit heavy 4K upscaling from T2I recipes.
          enhancementPreset: "base-only",
          enhancementRevision: "1",
          tiledRedrawEnabled: false,
          colorMatchEnabled: false,
          seedvr2Enabled: false,
          blendEnabled: false,
          modelUpscaleEnabled: false,
          negativePrompt: "",
          // Remove background hides the finishing controls; none may run unseen.
          ...(workflowId === "remove-background"
            ? {
                finalCleanup: false,
                restorationMode: "off" as const,
                tonalBalance: false,
                dlss5Enabled: false,
              }
            : {}),
        },
      });
    } else if (workflowId === "visual-guidance") {
      dispatchForm({
        type: "patch-fields",
        values: { editMode: "" },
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
      }
      setVisualGuidanceSource("off");
      dispatchForm({ type: "patch-fields", values: { visualRelayMode: "off" } });
      return;
    }

    const restoreSuspendedLoras: Partial<GenerationFormValues> =
      styleReferenceEnabled && styleReferenceRestoreRef.current
        ? { loras: styleReferenceRestoreRef.current.loras }
        : {};
    if (nextMode !== "style" && styleReferenceEnabled) {
      styleReferenceRestoreRef.current = null;
      styleReferenceGuidanceRestoreRef.current = null;
    }

    const clearConflicting = latestValuesRef.current.tiledRedrawEnabled ||
      latestValuesRef.current.anatomyReview ||
      Number(latestValuesRef.current.negativeGuidanceStrength) > 0;
    const conflictPatch: Partial<GenerationFormValues> = clearConflicting
      ? {
          tiledRedrawEnabled: false,
          colorMatchEnabled: false,
          anatomyReview: false,
          negativeGuidanceStrength: "0",
          ...enhancementTypeFields(options?.enhancement?.presets ?? [], {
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
        ? structureControlCapability?.compatible_models?.[0]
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
      const modeId = preferredVisualRelayMode() ?? activeRelayModes[0]?.id ?? "fast";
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
    if (activeWorkflowId !== "visual-guidance") {
      applyGuidanceMode(preferredGuidanceMode());
    }
  });

  return {
    applyGuidanceMode,
    guidanceCanvasMode,
    selectStudioWorkflow,
  };
}
