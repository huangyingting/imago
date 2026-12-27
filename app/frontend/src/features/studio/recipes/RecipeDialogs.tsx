import { Save } from "lucide-react";
import type { KeyboardEvent, RefObject } from "react";

import { Modal } from "../../../components/ui/Modal";
import { Button, ConfirmDialog, Field } from "../../../components/ui";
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
          className="recipe-switch-modal w-[min(480px,_100%)]"
          initialFocusRef={focus.nameRef}
        >
          <div className="modal__body recipe-editor-dialog p-3.5 gap-3">
            <Field
              id="recipe-name"
              label={text("Recipe name")}
              className="recipe-switch-dialog__field gap-1.5"
            >
              <input
                id="recipe-name"
                ref={focus.nameRef}
                className="min-h-[38px] py-[7px] px-2.5 bg-surface aria-[invalid=true]:border-hot"
                value={state.name}
                maxLength={80}
                onChange={(event) => actions.changeName(event.target.value)}
                onKeyDown={actions.saveOnEnter}
                disabled={state.busy}
                aria-invalid={Boolean(state.error)}
                aria-describedby={state.error ? "recipe-save-error" : undefined}
                required
              />
            </Field>
            <Field
              id="recipe-description"
              label={text("Description (optional)")}
              className="recipe-switch-dialog__field gap-1.5"
            >
              <input
                id="recipe-description"
                className="min-h-[38px] py-[7px] px-2.5 bg-surface aria-[invalid=true]:border-hot"
                value={state.description}
                maxLength={280}
                disabled={state.busy}
                onChange={(event) => actions.changeDescription(event.target.value)}
                onKeyDown={actions.saveOnEnter}
              />
            </Field>
            {state.error && (
              <p
                className="field__error"
                id="recipe-save-error"
                role="alert"
              >
                {state.error}
              </p>
            )}
            <div className="surface-row surface-row--wrap surface-row--end recipe-switch-dialog__actions max-tablet:grid max-tablet:grid-cols-1">
              <Button
                variant="secondary"
                onClick={actions.closeEditor}
                disabled={state.busy}
              >
                {text("Cancel")}
              </Button>
              <Button
                variant="primary"
                busy={state.busy}
                disabled={!state.name.trim()}
                icon={<Save size={15} aria-hidden="true" />}
                onClick={actions.saveRecipe}
              >
                {editorSubmitLabel}
              </Button>
            </div>
          </div>
        </Modal>
      )}
      {state.deletingRecipe && (
        <ConfirmDialog
          title={text("Delete recipe")}
          onClose={actions.closeDelete}
          onConfirm={actions.deleteRecipe}
          closeLabel={text("Close recipe dialog")}
          cancelLabel={text("Cancel")}
          confirmLabel={text("Delete")}
          busy={state.busy}
          confirmDisabled={!state.ready}
          className="recipe-switch-modal w-[min(480px,_100%)]"
          bodyClassName="recipe-switch-dialog p-3.5 gap-3"
          actionsClassName="surface-row surface-row--wrap surface-row--end recipe-switch-dialog__actions max-tablet:grid max-tablet:grid-cols-1"
          cancelButtonRef={focus.managementCancelRef}
        >
          <p className="text-muted text-sm leading-[1.55]">
            {text("Delete {name}?", {
              name: displayName(state.deletingRecipe),
            })}
          </p>
          <p className="text-muted text-sm leading-[1.55]">
            {text(
              "This removes the saved recipe. Current settings and prompt will stay on the canvas.",
            )}
          </p>
        </ConfirmDialog>
      )}
    </>
  );
}
