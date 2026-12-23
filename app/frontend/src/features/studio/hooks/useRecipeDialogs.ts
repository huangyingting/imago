import { useCallback, useRef, useState } from "react";

import type { RecipeConfirmation } from "../recipes/RecipeDialogs";

/** The Studio's recipe dialogs: the save editor, the copy-before-switch
 * editor, the confirmation prompts and the recipe menu, with the focus
 * they hand back when they close. */
export function useRecipeDialogs() {
  const [recipeEditorOpen, setRecipeEditorOpen] = useState(false);
  const [recipeName, setRecipeName] = useState("");
  const [recipeDescription, setRecipeDescription] = useState("");
  const [recipeBusy, setRecipeBusy] = useState(false);
  const [recipeError, setRecipeError] = useState<string | null>(null);
  const [confirmingRecipeAction, setConfirmingRecipeAction] =
    useState<RecipeConfirmation>(null);
  const [pendingRecipeId, setPendingRecipeId] = useState<string | null>(null);
  const [switchCopyEditorOpen, setSwitchCopyEditorOpen] = useState(false);
  const [recipeMenuOpen, setRecipeMenuOpen] = useState(false);
  const recipeEditorReturnTargetRef = useRef<"save" | "more">("save");
  const recipeSwitchCancelRef = useRef<HTMLButtonElement>(null);
  const recipeManagementCancelRef = useRef<HTMLButtonElement>(null);
  const restoreRecipeFocusRef = useRef(false);

  /** Close every recipe dialog without handing focus back. */
  const closeRecipeDialogs = useCallback(() => {
    restoreRecipeFocusRef.current = false;
    setRecipeEditorOpen(false);
    setSwitchCopyEditorOpen(false);
    setConfirmingRecipeAction(null);
    setPendingRecipeId(null);
    setRecipeError(null);
  }, []);

  return {
    recipeEditorOpen,
    setRecipeEditorOpen,
    recipeName,
    setRecipeName,
    recipeDescription,
    setRecipeDescription,
    recipeBusy,
    setRecipeBusy,
    recipeError,
    setRecipeError,
    confirmingRecipeAction,
    setConfirmingRecipeAction,
    pendingRecipeId,
    setPendingRecipeId,
    switchCopyEditorOpen,
    setSwitchCopyEditorOpen,
    recipeMenuOpen,
    setRecipeMenuOpen,
    recipeEditorReturnTargetRef,
    recipeSwitchCancelRef,
    recipeManagementCancelRef,
    restoreRecipeFocusRef,
    closeRecipeDialogs,
  };
}

export type RecipeDialogs = ReturnType<typeof useRecipeDialogs>;
