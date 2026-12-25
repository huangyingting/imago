import { useCallback, useRef, useState } from "react";

import type { Recipe } from "../../../types/api";

/** The Studio's recipe dialogs: the save/rename editor, the delete
 * confirmation, and the recipe picker popover, with the focus they hand back
 * when they close. */
export function useRecipeDialogs() {
  const [recipeEditorOpen, setRecipeEditorOpen] = useState(false);
  const [editingRecipe, setEditingRecipe] = useState<Recipe | null>(null);
  const [deletingRecipe, setDeletingRecipe] = useState<Recipe | null>(null);
  const [recipeName, setRecipeName] = useState("");
  const [recipeDescription, setRecipeDescription] = useState("");
  const [recipeBusy, setRecipeBusy] = useState(false);
  const [recipeError, setRecipeError] = useState<string | null>(null);
  const [recipeMenuOpen, setRecipeMenuOpen] = useState(false);
  const recipeEditorReturnTargetRef = useRef<"save" | "more">("save");
  const recipeManagementCancelRef = useRef<HTMLButtonElement>(null);
  const restoreRecipeFocusRef = useRef(false);

  /** Close every recipe dialog without handing focus back. */
  const closeRecipeDialogs = useCallback(() => {
    restoreRecipeFocusRef.current = false;
    setRecipeEditorOpen(false);
    setEditingRecipe(null);
    setDeletingRecipe(null);
    setRecipeError(null);
    setRecipeMenuOpen(false);
  }, []);

  return {
    recipeEditorOpen,
    setRecipeEditorOpen,
    editingRecipe,
    setEditingRecipe,
    deletingRecipe,
    setDeletingRecipe,
    recipeName,
    setRecipeName,
    recipeDescription,
    setRecipeDescription,
    recipeBusy,
    setRecipeBusy,
    recipeError,
    setRecipeError,
    recipeMenuOpen,
    setRecipeMenuOpen,
    recipeEditorReturnTargetRef,
    recipeManagementCancelRef,
    restoreRecipeFocusRef,
    closeRecipeDialogs,
  };
}

export type RecipeDialogs = ReturnType<typeof useRecipeDialogs>;
