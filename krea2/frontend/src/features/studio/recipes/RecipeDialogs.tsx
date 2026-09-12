import { BookmarkPlus, LoaderCircle, Save } from "lucide-react";
import type {
  KeyboardEvent,
  RefObject,
} from "react";

import { Modal } from "../../../components/Modal";
import type { Recipe } from "../../../types/api";
import type { ComposerTranslate } from "../text";

export type RecipeConfirmation = "defaults" | "delete" | "switch" | null;

export interface RecipeDialogsState {
  editorOpen: boolean;
  switchCopyEditorOpen: boolean;
  confirmingAction: RecipeConfirmation;
  selectedRecipe: Recipe | null;
  pendingRecipe: Recipe | null;
  originalRecipeId: string;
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
  returnToSwitch: () => void;
  cancelSwitch: () => void;
  closeManagement: () => void;
  setAsDefault: () => void;
  deleteRecipe: () => void;
  discardAndSwitch: () => void;
  saveAndSwitch: () => void;
  openSwitchCopyEditor: () => void;
}

export interface RecipeDialogsFocus {
  nameRef: RefObject<HTMLInputElement | null>;
  switchCancelRef: RefObject<HTMLButtonElement | null>;
  managementCancelRef: RefObject<HTMLButtonElement | null>;
}

interface RecipeDialogsProps {
  state: RecipeDialogsState;
  actions: RecipeDialogsActions;
  focus: RecipeDialogsFocus;
  displayName: (recipe: Recipe) => string;
  text: ComposerTranslate;
}

interface RecipeEditorProps {
  switching: boolean;
  state: RecipeDialogsState;
  actions: RecipeDialogsActions;
  focus: RecipeDialogsFocus;
  displayName: (recipe: Recipe) => string;
  text: ComposerTranslate;
}

function RecipeEditor({
  switching,
  state,
  actions,
  focus,
  displayName,
  text,
}: RecipeEditorProps) {
  const nameId = switching ? "recipe-switch-name" : "recipe-name";
  const descriptionId = switching
    ? "recipe-switch-description"
    : "recipe-description";
  const errorId = switching ? "recipe-switch-error" : "recipe-save-error";

  return (
    <div className="recipe-editor-dialog">
      {switching && (
        <p className="recipe-switch-dialog__message">
          {state.selectedRecipe
            ? text(
                "Save changes to {name} before switching to {target}?",
                {
                  name: displayName(state.selectedRecipe),
                  target: state.pendingRecipe
                    ? displayName(state.pendingRecipe)
                    : "",
                },
              )
            : text(
                "Save temporary settings before switching to {target}?",
                {
                  target: state.pendingRecipe
                    ? displayName(state.pendingRecipe)
                    : "",
                },
              )}
        </p>
      )}
      <label className="recipe-switch-dialog__field">
        <span>{text("Recipe name")}</span>
        <input
          id={nameId}
          ref={focus.nameRef}
          value={state.name}
          maxLength={80}
          onChange={(event) => actions.changeName(event.target.value)}
          onKeyDown={actions.saveOnEnter}
          disabled={state.busy}
          aria-invalid={Boolean(state.error)}
          aria-describedby={state.error ? errorId : undefined}
          required
        />
      </label>
      <label className="recipe-switch-dialog__field">
        <span>{text("Description (optional)")}</span>
        <input
          id={descriptionId}
          value={state.description}
          maxLength={280}
          disabled={state.busy}
          onChange={(event) => actions.changeDescription(event.target.value)}
          onKeyDown={actions.saveOnEnter}
        />
      </label>
      {state.error && (
        <p className="recipe-switch-dialog__error" id={errorId} role="alert">
          {state.error}
        </p>
      )}
      <div className="recipe-switch-dialog__actions">
        {switching && (
          <button
            type="button"
            className="text-button"
            onClick={actions.returnToSwitch}
            disabled={state.busy}
          >
            {text("Back")}
          </button>
        )}
        <button
          type="button"
          className="button button--secondary"
          ref={switching ? focus.switchCancelRef : undefined}
          onClick={switching ? actions.cancelSwitch : actions.closeEditor}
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
          {text(switching ? "Save & switch" : "Save recipe")}
        </button>
      </div>
    </div>
  );
}

export function RecipeDialogs({
  state,
  actions,
  focus,
  displayName,
  text,
}: RecipeDialogsProps) {
  return (
    <>
      {state.editorOpen && (
        <Modal
          title={text(
            state.selectedRecipe && !state.recipeDirty
              ? "Duplicate recipe"
              : "Save as new recipe",
          )}
          onClose={actions.closeEditor}
          closeLabel={text("Close recipe editor")}
          closeDisabled={state.busy}
          className="recipe-switch-modal"
          initialFocusRef={focus.nameRef}
        >
          <RecipeEditor
            switching={false}
            state={state}
            actions={actions}
            focus={focus}
            displayName={displayName}
            text={text}
          />
        </Modal>
      )}
      {state.confirmingAction === "defaults" && state.selectedRecipe && (
        <Modal
          title={text("Set default recipe")}
          onClose={actions.closeManagement}
          closeLabel={text("Close recipe dialog")}
          closeDisabled={state.busy}
          className="recipe-switch-modal"
          initialFocusRef={focus.managementCancelRef}
        >
          <div className="recipe-switch-dialog">
            <p className="recipe-switch-dialog__message">
              {text("Use {name} for new renders?", {
                name: displayName(state.selectedRecipe),
              })}
            </p>
            <div className="recipe-switch-dialog__actions">
              <button
                type="button"
                className="button button--secondary"
                ref={focus.managementCancelRef}
                onClick={actions.closeManagement}
                disabled={state.busy}
              >
                {text("Cancel")}
              </button>
              <button
                type="button"
                className="button button--primary"
                onClick={actions.setAsDefault}
                disabled={state.busy || !state.ready}
              >
                {text("Set default")}
              </button>
            </div>
          </div>
        </Modal>
      )}
      {state.confirmingAction === "delete" && state.selectedRecipe && (
        <Modal
          title={text("Delete recipe")}
          onClose={actions.closeManagement}
          closeLabel={text("Close recipe dialog")}
          closeDisabled={state.busy}
          className="recipe-switch-modal"
          initialFocusRef={focus.managementCancelRef}
        >
          <div className="recipe-switch-dialog">
            <p className="recipe-switch-dialog__message">
              {text("Delete {name}?", {
                name: displayName(state.selectedRecipe),
              })}
            </p>
            <p className="recipe-switch-dialog__message">
              {text(
                "This removes the saved recipe. Current settings and prompt will stay on the canvas.",
              )}
            </p>
            <div className="recipe-switch-dialog__actions">
              <button
                type="button"
                className="button button--secondary"
                ref={focus.managementCancelRef}
                onClick={actions.closeManagement}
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
      {state.confirmingAction === "switch" && state.pendingRecipe && (
        <Modal
          title={text(
            state.switchCopyEditorOpen
              ? "Save a copy before switching"
              : "Unsaved recipe changes",
          )}
          onClose={actions.cancelSwitch}
          closeLabel={text("Close recipe switch dialog")}
          closeDisabled={state.busy}
          className="recipe-switch-modal"
          initialFocusRef={focus.switchCancelRef}
        >
          {state.switchCopyEditorOpen ? (
            <RecipeEditor
              switching
              state={state}
              actions={actions}
              focus={focus}
              displayName={displayName}
              text={text}
            />
          ) : (
            <div className="recipe-switch-dialog">
              <p className="recipe-switch-dialog__message">
                {state.selectedRecipe
                  ? text(
                      "Save changes to {name} before switching to {target}?",
                      {
                        name: displayName(state.selectedRecipe),
                        target: displayName(state.pendingRecipe),
                      },
                    )
                  : text(
                      "Save temporary settings before switching to {target}?",
                      {
                        target: displayName(state.pendingRecipe),
                      },
                    )}
              </p>
              <div className="recipe-switch-dialog__actions">
                <button
                  type="button"
                  className="button button--secondary"
                  ref={focus.switchCancelRef}
                  onClick={actions.cancelSwitch}
                  disabled={state.busy}
                >
                  {text("Cancel")}
                </button>
                <button
                  type="button"
                  className="button button--danger-quiet"
                  onClick={actions.discardAndSwitch}
                  disabled={state.busy || !state.ready}
                >
                  {text("Discard & switch")}
                </button>
                {state.selectedRecipe &&
                state.selectedRecipe.id !== state.originalRecipeId ? (
                  <button
                    type="button"
                    className="button button--primary"
                    onClick={actions.saveAndSwitch}
                    disabled={state.busy || !state.ready}
                  >
                    <Save size={15} aria-hidden="true" />
                    {text("Save & switch")}
                  </button>
                ) : (
                  <button
                    type="button"
                    className="button button--primary"
                    onClick={actions.openSwitchCopyEditor}
                    disabled={state.busy || !state.ready}
                  >
                    <BookmarkPlus size={15} aria-hidden="true" />
                    {text("Save copy & switch")}
                  </button>
                )}
              </div>
            </div>
          )}
        </Modal>
      )}
    </>
  );
}
