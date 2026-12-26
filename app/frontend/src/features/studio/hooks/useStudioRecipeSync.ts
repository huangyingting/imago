import { type Dispatch, type MutableRefObject, type RefObject, type SetStateAction, useEffect, useMemo } from "react";

import type { NotificationInput } from "../../../hooks/useNotifications";
import {
  INITIAL_GENERATION_FORM,
  type GenerationErrors,
  type GenerationField,
  type GenerationFormValues,
  type VisualGuidanceSource,
} from "../../../lib/generation";
import type {
  ComposerOptions,
  GenerationDefaults,
  Recipe,
} from "../../../types/api";
import { formFromDefaults, formFromRecipe } from "../domain/hydration";
import { recipeWorkflowId } from "../domain/presentation";
import { canonicalRecipeFingerprint } from "../domain/recipeFingerprint";
import type { ComposerTextParams } from "../text";

export interface UseStudioRecipeSyncInput {
  c: (key: string, params?: ComposerTextParams) => string;
  options: ComposerOptions | null;
  defaults: GenerationDefaults | null;
  values: GenerationFormValues;
  recipes: Recipe[];
  selectedRecipeId: string;
  setSelectedRecipeId: Dispatch<SetStateAction<string>>;
  defaultRecipeId: string;
  originalRecipeId: string;
  recipeDataReady: boolean;
  visualGuidanceSource: VisualGuidanceSource;
  styleReferenceEnabled: boolean;
  visualRelayPresets: ComposerOptions["visual_relay_presets"] | undefined;
  restoredSeedRef: MutableRefObject<string | null>;
  recipeSelectionEstablishedRef: MutableRefObject<boolean>;
  settingsValidation: { errors: GenerationErrors };
  formRef: RefObject<HTMLFormElement | null>;
  setTouched: Dispatch<SetStateAction<Set<GenerationField>>>;
  setSubmitError: Dispatch<SetStateAction<string | null>>;
  revealInvalidSettings: (errors: GenerationErrors) => void;
  closeRecipeDialogs: () => void;
  onNotify: (input: NotificationInput) => void;
}

/**
 * Tracks the active Studio workflow, recipe fingerprint matching, dirty state,
 * auto-selection of matching saved recipes, and validation error surfacing.
 */
export function useStudioRecipeSync({
  c,
  options,
  defaults,
  values,
  recipes,
  selectedRecipeId,
  setSelectedRecipeId,
  defaultRecipeId,
  originalRecipeId,
  recipeDataReady,
  visualGuidanceSource,
  styleReferenceEnabled,
  visualRelayPresets,
  restoredSeedRef,
  recipeSelectionEstablishedRef,
  settingsValidation,
  formRef,
  setTouched,
  setSubmitError,
  revealInvalidSettings,
  closeRecipeDialogs,
  onNotify,
}: UseStudioRecipeSyncInput) {
  const studioWorkflows = useMemo(() => options?.workflows ?? [], [options]);
  const guidanceCanvas =
    visualGuidanceSource !== "off" || styleReferenceEnabled;
  const activeWorkflow =
    studioWorkflows.find((wf) =>
      values.editMode
        ? wf.edit_mode === values.editMode
        : !wf.edit_mode &&
          wf.canvas === (guidanceCanvas ? "guidance-references" : "prompt"),
    ) ?? null;
  const activeWorkflowId = activeWorkflow?.id;

  const selectedRecipe =
    recipes.find((recipe) => recipe.id === selectedRecipeId) ?? null;
  const recipeDisplayName = (recipe: Recipe) =>
    recipe.id === originalRecipeId ? c("Original") : recipe.name;
  const formForRecipe = (
    recipe: Recipe,
    baseDefaults: GenerationDefaults | null = defaults,
  ): GenerationFormValues => ({
    ...formFromRecipe(
      baseDefaults
        ? formFromDefaults(INITIAL_GENERATION_FORM, baseDefaults)
        : INITIAL_GENERATION_FORM,
      recipe,
      visualRelayPresets,
      undefined,
      options?.model_backends[recipe.params.model],
    ),
    ...(recipe.id === originalRecipeId && restoredSeedRef.current !== null
      ? { seed: restoredSeedRef.current }
      : {}),
  });
  const restoredSeed = restoredSeedRef.current;
  const recipeFingerprints = useMemo(
    () =>
      new Map(
        recipes.map((recipe) => [
          recipe.id,
          canonicalRecipeFingerprint(formForRecipe(recipe)),
        ]),
      ),
    [
      recipes,
      defaults,
      visualRelayPresets,
      options?.model_backends,
      originalRecipeId,
      restoredSeed,
    ],
  );
  const currentRecipeSnapshot = canonicalRecipeFingerprint(values);
  const recipeDirty =
    selectedRecipe !== null &&
    recipeFingerprints.get(selectedRecipe.id) !== currentRecipeSnapshot;
  const fallbackWorkflowId = studioWorkflows[0]?.id ?? "text-to-image";
  const modeRecipesForMatch = activeWorkflowId
    ? recipes.filter(
        (recipe) =>
          recipeWorkflowId(recipe, fallbackWorkflowId) === activeWorkflowId,
      )
    : recipes;
  const matchingSavedRecipe =
    modeRecipesForMatch.find(
      (recipe) =>
        recipe.id === defaultRecipeId &&
        recipeFingerprints.get(recipe.id) === currentRecipeSnapshot,
    ) ??
    modeRecipesForMatch.find(
      (recipe) => recipeFingerprints.get(recipe.id) === currentRecipeSnapshot,
    ) ??
    null;

  useEffect(() => {
    if (!recipeDataReady || selectedRecipeId || !matchingSavedRecipe) {
      return;
    }
    recipeSelectionEstablishedRef.current = true;
    setSelectedRecipeId(matchingSavedRecipe.id);
  }, [
    matchingSavedRecipe?.id,
    recipeDataReady,
    recipeSelectionEstablishedRef,
    selectedRecipeId,
    setSelectedRecipeId,
  ]);

  const revealSettingsErrors = () => {
    setTouched((current) => {
      const next = new Set(current);
      for (const [field, error] of Object.entries(settingsValidation.errors)) {
        if (error) {
          next.add(field as GenerationField);
        }
      }
      return next;
    });
    revealInvalidSettings(settingsValidation.errors);
    const firstError = Object.values(settingsValidation.errors).find(Boolean);
    if (firstError) {
      setSubmitError(firstError);
    }
    window.requestAnimationFrame(() => {
      const invalid = [
        ...(formRef.current?.querySelectorAll<HTMLElement>(
          '.composer__core-bar [aria-invalid="true"], .composer__rail [aria-invalid="true"]',
        ) ?? []),
      ].find((el) => !el.closest("[hidden]"));
      if (invalid) {
        invalid.focus();
      } else if (firstError) {
        onNotify({
          tone: "error",
          title: c("Could not update recipe"),
          description: firstError,
        });
      }
    });
  };

  const leaveRecipeDialogsForInvalidSettings = () => {
    closeRecipeDialogs();
    revealSettingsErrors();
  };

  return {
    studioWorkflows,
    activeWorkflow,
    activeWorkflowId,
    selectedRecipe,
    recipeDisplayName,
    formForRecipe,
    recipeDirty,
    revealSettingsErrors,
    leaveRecipeDialogsForInvalidSettings,
  };
}
