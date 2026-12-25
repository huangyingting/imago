import type { Dispatch, KeyboardEvent, RefObject, SetStateAction } from "react";
import type { NotificationInput } from "../../../hooks/useNotifications";
import { api, errorMessage } from "../../../lib/api";
import {
  type ActiveVisualGuidanceSource,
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
  StudioWorkflowDefinition,
  VisualRelayMode,
  VisualRelayPresetOption,
} from "../../../types/api";
import { canonicalRecipeFingerprint, imageInputs } from "../domain/recipeFingerprint";
import { formFromDefaults, formFromRecipe } from "../domain/hydration";
import { recipeWorkflowId } from "../domain/presentation";
import type { RecipeDialogs } from "./useRecipeDialogs";
import type { StudioForm } from "./studioForm";

export interface UseRecipeActionsInputs {
  form: StudioForm;
  /** The recipe dialogs' shared state (``useRecipeDialogs``). */
  dialogs: RecipeDialogs;
  activeWorkflow: StudioWorkflowDefinition | null;
  defaultRecipeId: string;
  defaults: GenerationDefaults | null;
  formForRecipe: (recipe: Recipe, baseDefaults?: GenerationDefaults | null) => GenerationFormValues;
  guidanceAfterRenderRef: RefObject<boolean>;
  lastVisualGuidanceSourceRef: RefObject<ActiveVisualGuidanceSource>;
  lastVisualRelayModeRef: RefObject<VisualRelayMode>;
  leaveRecipeDialogsForInvalidSettings: () => void;
  onNotify: (input: NotificationInput) => void;
  originalRecipeId: string;
  recipeDataReady: boolean;
  recipeDirty: boolean;
  recipeDisplayName: (recipe: Recipe) => string;
  recipeMenuButtonRef: RefObject<HTMLButtonElement | null>;
  recipeSelectionEstablishedRef: RefObject<boolean>;
  recipes: Recipe[];
  restoredSeedRef: RefObject<string | null>;
  revealSettingsErrors: () => void;
  selectedRecipe: Recipe | null;
  selectedRecipeId: string;
  setAttempted: Dispatch<SetStateAction<boolean>>;
  setDefaultRecipeId: Dispatch<SetStateAction<string>>;
  setDefaults: Dispatch<SetStateAction<GenerationDefaults | null>>;
  setOptions: Dispatch<SetStateAction<ComposerOptions | null>>;
  setOriginalRecipeId: Dispatch<SetStateAction<string>>;
  setRecipes: Dispatch<SetStateAction<Recipe[]>>;
  setSelectedRecipeId: Dispatch<SetStateAction<string>>;
  setStructureReference: Dispatch<SetStateAction<IdentityReference | null>>;
  setStyleReferenceEnabled: Dispatch<SetStateAction<boolean>>;
  setVisualGuidanceSource: Dispatch<SetStateAction<VisualGuidanceSource>>;
  settingsValidation: GenerationSettingsValidation;
  structureReference: IdentityReference | null;
  visualRelayPresets: { source: VisualRelayPresetOption[]; target: VisualRelayPresetOption[] } | undefined;
}

/** Preset-model recipe selection, saving, renaming, deletion, and 1-click default management. */
export function useRecipeActions({
  form,
  dialogs,
  activeWorkflow,
  defaultRecipeId,
  defaults,
  formForRecipe,
  guidanceAfterRenderRef,
  lastVisualGuidanceSourceRef,
  lastVisualRelayModeRef,
  leaveRecipeDialogsForInvalidSettings,
  onNotify,
  originalRecipeId,
  recipeDataReady,
  recipeDirty,
  recipeDisplayName,
  recipeMenuButtonRef,
  recipeSelectionEstablishedRef,
  recipes,
  restoredSeedRef,
  revealSettingsErrors,
  selectedRecipe,
  selectedRecipeId,
  setAttempted,
  setDefaultRecipeId,
  setDefaults,
  setOptions,
  setOriginalRecipeId,
  setRecipes,
  setSelectedRecipeId,
  setStructureReference,
  setStyleReferenceEnabled,
  setVisualGuidanceSource,
  settingsValidation,
  structureReference,
  visualRelayPresets,
}: UseRecipeActionsInputs) {
  const {
    c,
    dispatchForm,
    latestValuesRef,
    options,
    setSubmitError,
    setTouched,
    values,
  } = form;
  const {
    deletingRecipe,
    editingRecipe,
    recipeBusy,
    recipeDescription,
    recipeEditorReturnTargetRef,
    recipeName,
    restoreRecipeFocusRef,
    setDeletingRecipe,
    setEditingRecipe,
    setRecipeBusy,
    setRecipeDescription,
    setRecipeEditorOpen,
    setRecipeError,
    setRecipeMenuOpen,
    setRecipeName,
  } = dialogs;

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
      workflow: activeWorkflow?.id,
      ...settingsValidation.settings,
    };
  };

  const restoreRecipePickerFocus = () => {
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
    setRecipeMenuOpen(false);
    setRecipeError(null);
    const recipeValues = {
      ...formFromRecipe(
        latestValuesRef.current,
        recipe,
        visualRelayPresets,
        defaultDecodeVae,
        options?.model_backends[recipe.params.model],
      ),
      ...(recipe.id === originalRecipeId &&
      restoredSeedRef.current !== null
        ? { seed: restoredSeedRef.current }
        : {}),
    };
    if (recipeValues.visualRelayMode !== "off") {
      lastVisualRelayModeRef.current = recipeValues.visualRelayMode;
      lastVisualGuidanceSourceRef.current = "generated";
      setVisualGuidanceSource("generated");
      setStructureReference(null);
    } else if (!structureReference) {
      setVisualGuidanceSource("off");
    }
    const fallbackWorkflowId = options?.workflows[0]?.id ?? "text-to-image";
    const recipeWorkflow = options?.workflows.find(
      (item) => item.id === recipeWorkflowId(recipe, fallbackWorkflowId),
    );
    if (recipeWorkflow?.edit_mode) {
      setStyleReferenceEnabled(false);
      recipeValues.editMode = recipeWorkflow.edit_mode;
      if (recipeWorkflow.forces_png) recipeValues.outputFormat = "png";
    } else if (recipeWorkflow?.canvas === "prompt") {
      setStyleReferenceEnabled(false);
      setVisualGuidanceSource("off");
      setStructureReference(null);
      recipeValues.editMode = "";
    } else if (recipeWorkflow?.canvas === "guidance-references") {
      recipeValues.editMode = "";
    }
    // A visual-guidance recipe with Visual Relay off would otherwise leave
    // every guidance source off and lose its workflow.
    guidanceAfterRenderRef.current =
      recipeWorkflow?.canvas === "guidance-references";
    dispatchForm({ type: "apply-recipe", values: recipeValues });
    setTouched(new Set());
    setAttempted(false);
    setSubmitError(null);
    if (restoreFocus) {
      restoreRecipePickerFocus();
    }
  };

  /** Preset-model selection: applies immediately with zero interruption. */
  const selectRecipe = (recipeId: string) => {
    if (recipeBusy || !recipeDataReady) {
      return;
    }
    if (recipeId === selectedRecipeId && !recipeDirty) {
      setRecipeMenuOpen(false);
      restoreRecipePickerFocus();
      return;
    }
    applyRecipe(recipeId, true);
  };

  const openRecipeEditor = (returnTarget: "save" | "more" = "save") => {
    if (!settingsValidation.settings) {
      setRecipeMenuOpen(false);
      revealSettingsErrors();
      return;
    }
    setRecipeError(null);
    setRecipeMenuOpen(false);
    setEditingRecipe(null);
    setDeletingRecipe(null);
    setRecipeName(
      selectedRecipe && !recipeDirty
        ? c("{name} copy", {
            name: recipeDisplayName(selectedRecipe).slice(0, 75),
          })
        : "",
    );
    setRecipeDescription(selectedRecipe?.description ?? "");
    recipeEditorReturnTargetRef.current = returnTarget;
    setRecipeEditorOpen(true);
  };

  const openRenameEditor = (target: Recipe) => {
    if (recipeBusy || !recipeDataReady || target.id === originalRecipeId) {
      return;
    }
    setRecipeError(null);
    setRecipeMenuOpen(false);
    setDeletingRecipe(null);
    setEditingRecipe(target);
    setRecipeName(target.name);
    setRecipeDescription(target.description ?? "");
    recipeEditorReturnTargetRef.current = "more";
    setRecipeEditorOpen(true);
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
      const response = await api.createRecipe(draft);
      setRecipes((current) =>
        [...current, response.recipe].sort((left, right) =>
          left.name.localeCompare(right.name),
        ),
      );
      if (
        canonicalRecipeFingerprint(latestValuesRef.current) ===
        submittedValues
      ) {
        dispatchForm({
          type: "replace-values",
          values: {
            ...formForRecipe(response.recipe),
            ...imageInputs(latestValuesRef.current),
          },
        });
      } else {
        dispatchForm({ type: "sync-overrides" });
      }
      recipeSelectionEstablishedRef.current = true;
      setSelectedRecipeId(response.recipe.id);
      recipeEditorReturnTargetRef.current = "more";
      restoreRecipeFocusRef.current = true;
      setRecipeEditorOpen(false);
      setEditingRecipe(null);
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

  const renameRecipe = async (
    target: Recipe,
    name: string,
    description: string,
  ) => {
    if (!recipeDataReady || target.id === originalRecipeId) {
      return;
    }
    // Always preserve the target recipe's own stored parameters when editing
    // its metadata so renaming never overwrites another preset with canvas tweaks.
    const rawSeed = target.params.seed;
    const seed: number | bigint | "random" =
      rawSeed === "random"
        ? "random"
        : typeof rawSeed === "number"
          ? rawSeed
          : /^\d+$/.test(rawSeed.trim())
            ? BigInt(rawSeed.trim())
            : "random";
    const draft: RecipeDraft = {
      name,
      description,
      ...(target.workflow ? { workflow: target.workflow } : {}),
      params: { ...target.params, seed },
      enhancement: target.enhancement,
      output: target.output,
    };
    setRecipeBusy(true);
    setRecipeError(null);
    try {
      const response = await api.updateRecipe(target.id, draft);
      setRecipes((current) =>
        current
          .map((item) =>
            item.id === response.recipe.id ? response.recipe : item,
          )
          .sort((left, right) => left.name.localeCompare(right.name)),
      );
      restoreRecipeFocusRef.current = true;
      setRecipeEditorOpen(false);
      setEditingRecipe(null);
      setRecipeName("");
      setRecipeDescription("");
      onNotify({
        tone: "success",
        title: c("Recipe updated"),
      });
    } catch (error) {
      setRecipeError(errorMessage(error));
    } finally {
      setRecipeBusy(false);
    }
  };

  const saveEditorRecipe = async (name: string, description: string) => {
    if (editingRecipe) {
      await renameRecipe(editingRecipe, name, description);
    } else {
      await createRecipe(name, description);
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
    void saveEditorRecipe(recipeName.trim(), recipeDescription.trim());
  };

  const closeRecipeEditor = () => {
    restoreRecipeFocusRef.current = true;
    setRecipeEditorOpen(false);
    setEditingRecipe(null);
    setRecipeError(null);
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
    setRecipeMenuOpen(false);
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
            ...imageInputs(latestValuesRef.current),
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

  const openDeleteConfirm = (target: Recipe) => {
    if (
      recipeBusy ||
      !recipeDataReady ||
      target.id === originalRecipeId ||
      target.id === defaultRecipeId
    ) {
      return;
    }
    setRecipeMenuOpen(false);
    setDeletingRecipe(target);
  };

  const closeDeleteConfirm = () => {
    if (recipeBusy) {
      return;
    }
    setDeletingRecipe(null);
    restoreRecipePickerFocus();
  };

  const deleteRecipe = async () => {
    const target = deletingRecipe;
    if (
      !recipeDataReady ||
      !target ||
      target.id === originalRecipeId ||
      target.id === defaultRecipeId
    ) {
      return;
    }
    setRecipeBusy(true);
    try {
      const nextRecipes = recipes.filter((item) => item.id !== target.id);
      await api.deleteRecipe(target.id);
      setRecipes(nextRecipes);
      if (target.id === selectedRecipeId) {
        const currentSnapshot = canonicalRecipeFingerprint(
          latestValuesRef.current,
        );
        const fallbackWorkflowId = options?.workflows[0]?.id ?? "text-to-image";
        const modeRecipes = activeWorkflow?.id
          ? nextRecipes.filter(
              (item) =>
                recipeWorkflowId(item, fallbackWorkflowId) ===
                activeWorkflow.id,
            )
          : nextRecipes;
        const matchingRecipe =
          modeRecipes.find(
            (recipe) =>
              recipe.id === defaultRecipeId &&
              canonicalRecipeFingerprint(formForRecipe(recipe)) ===
                currentSnapshot,
          ) ??
          modeRecipes.find(
            (recipe) =>
              canonicalRecipeFingerprint(formForRecipe(recipe)) ===
              currentSnapshot,
          ) ??
          null;
        recipeSelectionEstablishedRef.current = true;
        setSelectedRecipeId(matchingRecipe?.id ?? "");
      }
      setDeletingRecipe(null);
      setRecipeMenuOpen(false);
      restoreRecipePickerFocus();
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

  /** 1-click default starring without an interruption dialog. */
  const setAsDefault = async (recipeId: string) => {
    if (
      !recipeDataReady ||
      recipeBusy ||
      !recipeId ||
      recipeId === defaultRecipeId
    ) {
      return;
    }
    setRecipeBusy(true);
    try {
      const response = await api.setDefaultRecipe(recipeId);
      setDefaults(response);
      setOptions(response.options);
      setDefaultRecipeId(response.default_recipe_id);
      setOriginalRecipeId(response.original_recipe_id);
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
    closeDeleteConfirm,
    closeRecipeEditor,
    deleteRecipe,
    openDeleteConfirm,
    openRecipeEditor,
    openRenameEditor,
    saveEditorRecipe,
    saveRecipeOnEnter,
    selectRecipe,
    setAsDefault,
    updateRecipe,
  };
}
