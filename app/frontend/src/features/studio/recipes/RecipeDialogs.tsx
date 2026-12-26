import { LoaderCircle, Save } from "lucide-react";
import type { KeyboardEvent, RefObject } from "react";

import { Modal } from "../../../components/Modal";
import type { Recipe } from "../../../types/api";
import type { ComposerTranslate } from "../text";

export interface RecipeDialogsState {
  editorOpen: boolean;
  editingRecipe: Recipe | null;
  deletingRecipe: Recipe | null;
  selectedRecipe: Recipe | null;
  recipeDirty: boolean;
  name: string;
  description: string;
  error: string | null;
  busy: boolean;
  ready: boolean;
}

export interface RecipeDialogsActions {
  closeEditor: () => void;
  changeName: (value: string) => void;
  changeDescription: (value: string) => void;
  saveOnEnter: (event: KeyboardEvent<HTMLInputElement>) => void;
  saveRecipe: () => void;
  closeDelete: () => void;
  deleteRecipe: () => void;
}

export interface RecipeDialogsFocus {
  nameRef: RefObject<HTMLInputElement | null>;
  managementCancelRef: RefObject<HTMLButtonElement | null>;
}

interface RecipeDialogsProps {
  state: RecipeDialogsState;
  actions: RecipeDialogsActions;
  focus: RecipeDialogsFocus;
  displayName: (recipe: Recipe) => string;
  text: ComposerTranslate;
}

export function RecipeDialogs({
  state,
  actions,
  focus,
  displayName,
  text,
}: RecipeDialogsProps) {
  const editorTitle = state.editingRecipe
    ? text("Rename recipe")
    : state.selectedRecipe && !state.recipeDirty
      ? text("Duplicate recipe")
      : text("Save as new recipe");

  const editorSubmitLabel = state.editingRecipe
    ? text("Save changes")
    : text("Save recipe");

  return (
    <>
      {state.editorOpen && (
        <Modal
          title={editorTitle}
          onClose={actions.closeEditor}
          closeLabel={text("Close recipe editor")}
          closeDisabled={state.busy}
          size="sm"
          className="recipe-switch-modal"
          initialFocusRef={focus.nameRef}
        >
          <div className="modal__body recipe-editor-dialog">
            <label className="field recipe-switch-dialog__field">
              <span>{text("Recipe name")}</span>
              <input
                id="recipe-name"
                ref={focus.nameRef}
                value={state.name}
                maxLength={80}
                onChange={(event) => actions.changeName(event.target.value)}
                onKeyDown={actions.saveOnEnter}
                disabled={state.busy}
                aria-invalid={Boolean(state.error)}
                aria-describedby={state.error ? "recipe-save-error" : undefined}
                required
              />
            </label>
            <label className="field recipe-switch-dialog__field">
              <span>{text("Description (optional)")}</span>
              <input
                id="recipe-description"
                value={state.description}
                maxLength={280}
                disabled={state.busy}
                onChange={(event) => actions.changeDescription(event.target.value)}
                onKeyDown={actions.saveOnEnter}
              />
            </label>
            {state.error && (
              <p
                className="field__error"
                id="recipe-save-error"
                role="alert"
              >
                {state.error}
              </p>
            )}
            <div className="surface-row surface-row--wrap surface-row--end recipe-switch-dialog__actions">
              <button
                type="button"
                className="button button--secondary"
                onClick={actions.closeEditor}
                disabled={state.busy}
              >
                {text("Cancel")}
              </button>
              <button
                type="button"
                className="button button--primary"
                disabled={state.busy || !state.name.trim()}
                aria-busy={state.busy}
                onClick={actions.saveRecipe}
              >
                {state.busy ? (
                  <LoaderCircle className="spin" size={15} aria-hidden="true" />
                ) : (
                  <Save size={15} aria-hidden="true" />
                )}
                {editorSubmitLabel}
              </button>
            </div>
          </div>
        </Modal>
      )}
      {state.deletingRecipe && (
        <Modal
          title={text("Delete recipe")}
          onClose={actions.closeDelete}
          closeLabel={text("Close recipe dialog")}
          closeDisabled={state.busy}
          size="sm"
          className="recipe-switch-modal"
          initialFocusRef={focus.managementCancelRef}
        >
          <div className="modal__body recipe-switch-dialog">
            <p className="recipe-switch-dialog__message">
              {text("Delete {name}?", {
                name: displayName(state.deletingRecipe),
              })}
            </p>
            <p className="recipe-switch-dialog__message">
              {text(
                "This removes the saved recipe. Current settings and prompt will stay on the canvas.",
              )}
            </p>
            <div className="surface-row surface-row--wrap surface-row--end recipe-switch-dialog__actions">
              <button
                type="button"
                className="button button--secondary"
                ref={focus.managementCancelRef}
                onClick={actions.closeDelete}
                disabled={state.busy}
              >
                {text("Cancel")}
              </button>
              <button
                type="button"
                className="button button--danger"
                onClick={actions.deleteRecipe}
                disabled={state.busy || !state.ready}
              >
                {text("Delete")}
              </button>
            </div>
          </div>
        </Modal>
      )}
    </>
  );
}
