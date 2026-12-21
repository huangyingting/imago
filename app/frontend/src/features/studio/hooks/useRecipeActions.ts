import type { ActionDispatch, Dispatch, KeyboardEvent, RefObject, SetStateAction } from "react";
import type { NotificationInput } from "../../../hooks/useNotifications";
import { api, errorMessage } from "../../../lib/api";
import {
  type ActiveVisualGuidanceSource,
  type GenerationField,
  type GenerationFormValues,
  INITIAL_GENERATION_FORM,
  type VisualGuidanceSource,
} from "../../../lib/generation";
import type { GenerationSettingsValidation } from "../../../lib/generation/form";
import type {
  ComposerOptions,
  GenerationDefaults,
  IdentityReference,
  Recipe,
  RecipeDraft,
  VisualRelayPresetOption,
} from "../../../types/api";
import { canonicalRecipeFingerprint } from "../domain/recipeFingerprint";
import { formFromDefaults, formFromRecipe } from "../domain/hydration";
import type { StudioWorkflowId } from "../domain/sections";
import type { RecipeConfirmation } from "../recipes/RecipeDialogs";
import type { StudioFormEvent } from "../state/studioFormReducer";
import type { ComposerTextParams } from "../text";

export interface UseRecipeActionsInputs {
  activeWorkflowId: StudioWorkflowId;
  c: (key: string, params?: ComposerTextParams) => string;
  defaultRecipeId: string;
  defaults: GenerationDefaults | null;
  dispatchForm: ActionDispatch<[event: StudioFormEvent]>;
  formForRecipe: (recipe: Recipe, baseDefaults?: GenerationDefaults | null) => GenerationFormValues;
  formRef: RefObject<HTMLFormElement | null>;
  guidanceAfterRecipeRef: RefObject<boolean>;
  hasUnsavedRecipeChanges: boolean;
  lastVisualGuidanceSourceRef: RefObject<ActiveVisualGuidanceSource>;
  lastVisualRelayModeRef: RefObject<"fast" | "fidelity">;
  latestValuesRef: RefObject<GenerationFormValues>;
  leaveRecipeDialogsForInvalidSettings: () => void;
  onNotify: (input: NotificationInput) => void;
  options: ComposerOptions | null;
  originalRecipeId: string;
  pendingRecipeId: string | null;
  recipeBusy: boolean;
  recipeDataReady: boolean;
  recipeDescription: string;
  recipeDirty: boolean;
  recipeDisplayName: (recipe: Recipe) => string;
  recipeEditorReturnTargetRef: RefObject<"save" | "more">;
  recipeMenuButtonRef: RefObject<HTMLButtonElement | null>;
  recipeName: string;
  recipeSelectionEstablishedRef: RefObject<boolean>;
  recipeSwitchCancelRef: RefObject<HTMLButtonElement | null>;
  recipes: Recipe[];
  restoreRecipeFocusRef: RefObject<boolean>;
  restoredSeedRef: RefObject<string | null>;
  revealSettingsErrors: () => void;
  selectedRecipe: Recipe | null;
  selectedRecipeId: string;
  setAttempted: Dispatch<SetStateAction<boolean>>;
  setConfirmingRecipeAction: Dispatch<SetStateAction<RecipeConfirmation>>;
  setDefaultRecipeId: Dispatch<SetStateAction<string>>;
  setDefaults: Dispatch<SetStateAction<GenerationDefaults | null>>;
  setOptions: Dispatch<SetStateAction<ComposerOptions | null>>;
  setOriginalRecipeId: Dispatch<SetStateAction<string>>;
  setPendingRecipeId: Dispatch<SetStateAction<string | null>>;
  setRecipeBusy: Dispatch<SetStateAction<boolean>>;
  setRecipeDescription: Dispatch<SetStateAction<string>>;
  setRecipeEditorOpen: Dispatch<SetStateAction<boolean>>;
  setRecipeError: Dispatch<SetStateAction<string | null>>;
  setRecipeMenuOpen: Dispatch<SetStateAction<boolean>>;
  setRecipeName: Dispatch<SetStateAction<string>>;
  setRecipes: Dispatch<SetStateAction<Recipe[]>>;
  setSelectedRecipeId: Dispatch<SetStateAction<string>>;
  setStructureReference: Dispatch<SetStateAction<IdentityReference | null>>;
  setStyleReferenceEnabled: Dispatch<SetStateAction<boolean>>;
  setSubmitError: Dispatch<SetStateAction<string | null>>;
  setSwitchCopyEditorOpen: Dispatch<SetStateAction<boolean>>;
  setTouched: Dispatch<SetStateAction<Set<GenerationField>>>;
  setVisualGuidanceSource: Dispatch<SetStateAction<VisualGuidanceSource>>;
  settingsValidation: GenerationSettingsValidation;
  structureReference: IdentityReference | null;
  values: GenerationFormValues;
  visualRelayPresets: { source: VisualRelayPresetOption[]; target: VisualRelayPresetOption[]; } | undefined;
}

/** Recipe selection, editing, saving, switching, deletion, and default selection for the Studio. */
export function useRecipeActions({
  activeWorkflowId,
  c,
  defaultRecipeId,
  defaults,
  dispatchForm,
  formForRecipe,
  formRef,
  guidanceAfterRecipeRef,
  hasUnsavedRecipeChanges,
  lastVisualGuidanceSourceRef,
  lastVisualRelayModeRef,
  latestValuesRef,
  leaveRecipeDialogsForInvalidSettings,
  onNotify,
  options,
  originalRecipeId,
  pendingRecipeId,
  recipeBusy,
  recipeDataReady,
  recipeDescription,
  recipeDirty,
  recipeDisplayName,
  recipeEditorReturnTargetRef,
  recipeMenuButtonRef,
  recipeName,
  recipeSelectionEstablishedRef,
  recipeSwitchCancelRef,
  recipes,
  restoreRecipeFocusRef,
  restoredSeedRef,
  revealSettingsErrors,
  selectedRecipe,
  selectedRecipeId,
  setAttempted,
  setConfirmingRecipeAction,
  setDefaultRecipeId,
  setDefaults,
  setOptions,
  setOriginalRecipeId,
  setPendingRecipeId,
  setRecipeBusy,
  setRecipeDescription,
  setRecipeEditorOpen,
  setRecipeError,
  setRecipeMenuOpen,
  setRecipeName,
  setRecipes,
  setSelectedRecipeId,
  setStructureReference,
  setStyleReferenceEnabled,
  setSubmitError,
  setSwitchCopyEditorOpen,
  setTouched,
  setVisualGuidanceSource,
  settingsValidation,
  structureReference,
  values,
  visualRelayPresets,
}: UseRecipeActionsInputs) {
  const recipeDraft = (
    name: string,
    description: string,
  ): RecipeDraft | null => {
    if (!settingsValidation.settings) {
      leaveRecipeDialogsForInvalidSettings();
      return null;
    }
    return {
      name,
      description,
      workflow: activeWorkflowId,
      ...settingsValidation.settings,
    };
  };

  const restoreRecipeSelectorFocus = () => {
    window.requestAnimationFrame(() => {
      formRef.current
        ?.querySelector<HTMLButtonElement>("#generation-recipe")
        ?.focus({ preventScroll: true });
    });
  };

  const restoreRecipeMenuFocus = () => {
    window.requestAnimationFrame(() => {
      recipeMenuButtonRef.current?.focus({ preventScroll: true });
    });
  };

  const applyRecipe = (recipeId: string, restoreFocus = false) => {
    const recipe = recipes.find((item) => item.id === recipeId);
    if (!recipe) return;
    const defaultDecodeVae = defaults
      ? formFromDefaults(INITIAL_GENERATION_FORM, defaults).decodeVae
      : undefined;
    recipeSelectionEstablishedRef.current = true;
    setSelectedRecipeId(recipeId);
    setConfirmingRecipeAction(null);
    setPendingRecipeId(null);
    setSwitchCopyEditorOpen(false);
    setRecipeMenuOpen(false);
    setRecipeError(null);
    const recipeValues = {
      ...formFromRecipe(
        latestValuesRef.current,
        recipe,
        visualRelayPresets,
        defaultDecodeVae,
        options?.model_backends?.[recipe.params.model],
      ),
      ...(recipe.id === originalRecipeId &&
      restoredSeedRef.current !== null
        ? { seed: restoredSeedRef.current }
        : {}),
    };
    if (
      recipeValues.performanceMode !== "standard" ||
      recipeValues.variationMode !== "stable"
    ) {
      setVisualGuidanceSource("off");
      setStructureReference(null);
    } else if (recipeValues.visualRelayMode !== "off") {
      lastVisualRelayModeRef.current = recipeValues.visualRelayMode;
      lastVisualGuidanceSourceRef.current = "generated";
      setVisualGuidanceSource("generated");
      setStructureReference(null);
    } else if (!structureReference) {
      setVisualGuidanceSource("off");
    }
    if (recipe.workflow === "image-edit") {
      setStyleReferenceEnabled(false);
      recipeValues.editMode = "instruction";
    } else if (recipe.workflow === "remove-background") {
      setStyleReferenceEnabled(false);
      recipeValues.editMode = "remove_background";
      recipeValues.outputFormat = "png";
    } else if (recipe.workflow === "text-to-image") {
      setStyleReferenceEnabled(false);
      setVisualGuidanceSource("off");
      setStructureReference(null);
      recipeValues.editMode = "";
    } else if (recipe.workflow === "visual-guidance") {
      recipeValues.editMode = "";
    }
    // A visual-guidance recipe with Visual Relay off would otherwise leave
    // every guidance source off and lose its workflow.
    guidanceAfterRecipeRef.current = recipe.workflow === "visual-guidance";
    dispatchForm({ type: "apply-recipe", values: recipeValues });
    setTouched(new Set());
    setAttempted(false);
    setSubmitError(null);
    if (restoreFocus) {
      restoreRecipeSelectorFocus();
    }
  };

  const requestRecipeSelection = (recipeId: string) => {
    if (
      recipeBusy ||
      !recipeDataReady ||
      recipeId === selectedRecipeId
    ) {
      return;
    }
    if (hasUnsavedRecipeChanges) {
      setPendingRecipeId(recipeId);
      setConfirmingRecipeAction("switch");
      setRecipeError(null);
      return;
    }
    applyRecipe(recipeId);
  };

  const openRecipeEditor = (
    continuePendingSwitch = false,
    returnTarget: "save" | "more" = "save",
  ) => {
    if (!settingsValidation.settings) {
      if (continuePendingSwitch) {
        leaveRecipeDialogsForInvalidSettings();
      } else {
        revealSettingsErrors();
      }
      return;
    }
    setRecipeError(null);
    setRecipeMenuOpen(false);
    setRecipeName(
      selectedRecipe
        ? c("{name} copy", {
            name: recipeDisplayName(selectedRecipe).slice(0, 75),
          })
        : "",
    );
    setRecipeDescription(selectedRecipe?.description ?? "");
    if (continuePendingSwitch) {
      setSwitchCopyEditorOpen(true);
    } else {
      recipeEditorReturnTargetRef.current = returnTarget;
      setRecipeEditorOpen(true);
      setConfirmingRecipeAction(null);
      setPendingRecipeId(null);
    }
  };

  const createRecipe = async (name: string, description: string) => {
    if (!recipeDataReady) {
      return;
    }
    const draft = recipeDraft(name, description);
    if (!draft) {
      return;
    }
    const submittedValues = canonicalRecipeFingerprint(values);
    setRecipeBusy(true);
    setRecipeError(null);
    try {
      const switchTargetId = pendingRecipeId;
      const response = await api.createRecipe(draft);
      setRecipes((current) =>
        [...current, response.recipe].sort((left, right) =>
          left.name.localeCompare(right.name),
        ),
      );
      setSwitchCopyEditorOpen(false);
      if (switchTargetId) {
        if (
          canonicalRecipeFingerprint(latestValuesRef.current) ===
          submittedValues
        ) {
          applyRecipe(switchTargetId, true);
        } else {
          recipeSelectionEstablishedRef.current = true;
          setSelectedRecipeId(response.recipe.id);
          setConfirmingRecipeAction("switch");
          restoreRecipeSelectorFocus();
        }
        restoreRecipeFocusRef.current = false;
      } else {
        if (
          canonicalRecipeFingerprint(latestValuesRef.current) ===
          submittedValues
        ) {
          dispatchForm({
            type: "replace-values",
            values: {
              ...formForRecipe(response.recipe),
              prompt: latestValuesRef.current.prompt,
              editMode: latestValuesRef.current.editMode,
              editSource: latestValuesRef.current.editSource,
              editReferences: latestValuesRef.current.editReferences,
              editMask: latestValuesRef.current.editMask,
              editStrength: latestValuesRef.current.editStrength,
              editResolution: latestValuesRef.current.editResolution,
              editUseSourceSize: latestValuesRef.current.editUseSourceSize,
            },
          });
        } else {
          dispatchForm({ type: "sync-overrides" });
        }
        recipeSelectionEstablishedRef.current = true;
        setSelectedRecipeId(response.recipe.id);
        recipeEditorReturnTargetRef.current = "more";
        restoreRecipeFocusRef.current = true;
      }
      setRecipeEditorOpen(false);
      setRecipeName("");
      setRecipeDescription("");
      onNotify({
        tone: "success",
        title: c("Recipe saved"),
      });
    } catch (error) {
      setRecipeError(errorMessage(error));
    } finally {
      setRecipeBusy(false);
    }
  };

  const saveRecipeOnEnter = (event: KeyboardEvent<HTMLInputElement>) => {
    if (event.key !== "Enter" || event.nativeEvent.isComposing) {
      return;
    }
    event.preventDefault();
    if (recipeBusy || !recipeName.trim()) {
      return;
    }
    void createRecipe(recipeName.trim(), recipeDescription.trim());
  };

  const closeRecipeEditor = () => {
    const restoreSelectorFocus = pendingRecipeId !== null;
    restoreRecipeFocusRef.current = !restoreSelectorFocus;
    setRecipeEditorOpen(false);
    setRecipeError(null);
    setPendingRecipeId(null);
    setConfirmingRecipeAction(null);
    if (restoreSelectorFocus) {
      restoreRecipeSelectorFocus();
    }
  };

  const updateRecipe = async (reconcile = true): Promise<boolean> => {
    if (
      !recipeDataReady ||
      !selectedRecipe ||
      selectedRecipe.id === originalRecipeId
    ) {
      return false;
    }
    const draft = recipeDraft(
      selectedRecipe.name,
      selectedRecipe.description,
    );
    if (!draft) {
      return false;
    }
    const submittedValues = canonicalRecipeFingerprint(values);
    setRecipeBusy(true);
    try {
      const response = await api.updateRecipe(selectedRecipe.id, draft);
      const nextDefaults =
        response.recipe.id === defaultRecipeId && defaults
          ? {
              ...defaults,
              params: response.recipe.params,
              enhancement: response.recipe.enhancement,
              output: {
                ...defaults.output,
                subdir: response.recipe.output.subdir,
                format:
                  response.recipe.output.format ?? defaults.output.format,
              },
            }
          : defaults;
      setRecipes((current) =>
        current.map((item) =>
          item.id === response.recipe.id ? response.recipe : item,
        ),
      );
      if (response.recipe.id === defaultRecipeId) {
        setDefaults((current) =>
          current
            ? {
                ...current,
                params: response.recipe.params,
                enhancement: response.recipe.enhancement,
                output: {
                  ...current.output,
                  subdir: response.recipe.output.subdir,
                  format:
                    response.recipe.output.format ?? current.output.format,
                },
              }
            : current,
        );
      }
      if (
        reconcile &&
        canonicalRecipeFingerprint(latestValuesRef.current) === submittedValues
      ) {
        dispatchForm({
          type: "replace-values",
          values: {
            ...formForRecipe(response.recipe, nextDefaults),
            prompt: latestValuesRef.current.prompt,
            editMode: latestValuesRef.current.editMode,
            editSource: latestValuesRef.current.editSource,
            editReferences: latestValuesRef.current.editReferences,
            editMask: latestValuesRef.current.editMask,
            editStrength: latestValuesRef.current.editStrength,
            editResolution: latestValuesRef.current.editResolution,
            editUseSourceSize: latestValuesRef.current.editUseSourceSize,
          },
        });
      }
      onNotify({
        tone: "success",
        title: c("Recipe updated"),
      });
      return true;
    } catch (error) {
      onNotify({
        tone: "error",
        title: c("Could not update recipe"),
        description: errorMessage(error),
      });
      return false;
    } finally {
      setRecipeBusy(false);
    }
  };

  const saveAndSwitchRecipe = async () => {
    const targetId = pendingRecipeId;
    const submittedValues = canonicalRecipeFingerprint(values);
    if (!targetId || !(await updateRecipe(false))) {
      return;
    }
    if (
      canonicalRecipeFingerprint(latestValuesRef.current) !== submittedValues
    ) {
      return;
    }
    applyRecipe(targetId, true);
  };

  const discardAndSwitchRecipe = () => {
    if (!pendingRecipeId) {
      return;
    }
    applyRecipe(pendingRecipeId, true);
  };

  const cancelRecipeSwitch = () => {
    setPendingRecipeId(null);
    setConfirmingRecipeAction(null);
    setSwitchCopyEditorOpen(false);
    setRecipeError(null);
  };

  const closeRecipeManagementDialog = () => {
    if (recipeBusy) {
      return;
    }
    setConfirmingRecipeAction(null);
    restoreRecipeMenuFocus();
  };

  const returnToRecipeSwitch = () => {
    setSwitchCopyEditorOpen(false);
    setRecipeError(null);
    window.requestAnimationFrame(() => {
      recipeSwitchCancelRef.current?.focus({ preventScroll: true });
    });
  };

  const deleteRecipe = async () => {
    if (
      !recipeDataReady ||
      !selectedRecipe ||
      selectedRecipe.id === originalRecipeId ||
      selectedRecipe.id === defaultRecipeId
    ) {
      return;
    }
    setRecipeBusy(true);
    try {
      const deletedRecipe = selectedRecipe;
      const nextRecipes = recipes.filter(
        (item) => item.id !== deletedRecipe.id,
      );
      await api.deleteRecipe(selectedRecipe.id);
      const currentSnapshot = canonicalRecipeFingerprint(
        latestValuesRef.current,
      );
      const matchingRecipe =
        nextRecipes.find(
          (recipe) =>
            recipe.id === defaultRecipeId &&
            canonicalRecipeFingerprint(formForRecipe(recipe)) ===
              currentSnapshot,
        ) ??
        nextRecipes.find(
          (recipe) =>
            canonicalRecipeFingerprint(formForRecipe(recipe)) ===
              currentSnapshot,
        ) ??
        null;
      setRecipes(nextRecipes);
      recipeSelectionEstablishedRef.current = true;
      setSelectedRecipeId(matchingRecipe?.id ?? "");
      setConfirmingRecipeAction(null);
      setRecipeMenuOpen(false);
      restoreRecipeSelectorFocus();
      onNotify({
        tone: "success",
        title: c("Recipe deleted"),
      });
    } catch (error) {
      onNotify({
        tone: "error",
        title: c("Could not delete recipe"),
        description: errorMessage(error),
      });
    } finally {
      setRecipeBusy(false);
    }
  };

  const setAsDefault = async () => {
    if (!recipeDataReady || !selectedRecipe || recipeDirty) {
      return;
    }
    setRecipeBusy(true);
    try {
      const response = await api.setDefaultRecipe(selectedRecipe.id);
      setDefaults(response);
      setOptions(response.options);
      setDefaultRecipeId(response.default_recipe_id);
      setOriginalRecipeId(response.original_recipe_id);
      setSelectedRecipeId(response.default_recipe_id);
      setConfirmingRecipeAction(null);
      restoreRecipeMenuFocus();
      onNotify({
        tone: "success",
        title: c("Default recipe changed"),
      });
    } catch (error) {
      onNotify({
        tone: "error",
        title: c("Could not change default recipe"),
        description: errorMessage(error),
      });
    } finally {
      setRecipeBusy(false);
    }
  };

  return {
    applyRecipe,
    cancelRecipeSwitch,
    closeRecipeEditor,
    closeRecipeManagementDialog,
    createRecipe,
    deleteRecipe,
    discardAndSwitchRecipe,
    openRecipeEditor,
    requestRecipeSelection,
    returnToRecipeSwitch,
    saveAndSwitchRecipe,
    saveRecipeOnEnter,
    setAsDefault,
    updateRecipe,
  };
}
