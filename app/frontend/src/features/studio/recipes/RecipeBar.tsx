import {
  BookmarkPlus,
  Check,
  Ellipsis,
  Layers,
  RotateCcw,
  Save,
  Trash2,
} from "lucide-react";
import type {
  FocusEventHandler,
  KeyboardEventHandler,
  RefObject,
} from "react";

import { Select } from "../../../components/Select";
import type { Recipe, StudioWorkflowDefinition } from "../../../types/api";
import type { ComposerTranslate } from "../text";

export interface RecipeBarState {
  workflows?: StudioWorkflowDefinition[];
  activeWorkflowId?: string;
  workflowBusy?: boolean;
  recipes: Recipe[];
  selectedRecipe: Recipe | null;
  selectedRecipeId: string;
  originalRecipeId: string;
  defaultRecipeId: string;
  recipeDirty: boolean;
  hasUnsavedRecipeChanges: boolean;
  busy: boolean;
  ready: boolean;
  menuOpen: boolean;
}

export interface RecipeBarActions {
  selectWorkflow?: (workflowId: string) => void;
  selectRecipe: (recipeId: string) => void;
  toggleMenu: () => void;
  openCopyEditor: (returnTarget?: "save" | "more") => void;
  confirmDefault: () => void;
  confirmDelete: () => void;
  discardSelectedChanges: () => void;
  saveSelectedChanges: () => void | Promise<boolean>;
  discardTemporaryChanges: () => void;
}

export interface RecipeBarFocus {
  menuRef: RefObject<HTMLDivElement | null>;
  menuButtonRef: RefObject<HTMLButtonElement | null>;
  saveButtonRef: RefObject<HTMLButtonElement | null>;
  onMenuBlur: FocusEventHandler<HTMLDivElement>;
  onMenuButtonKeyDown: KeyboardEventHandler<HTMLButtonElement>;
}

interface RecipeBarProps {
  state: RecipeBarState;
  actions: RecipeBarActions;
  focus: RecipeBarFocus;
  displayName: (recipe: Recipe) => string;
  text: ComposerTranslate;
}

export function RecipeBar({
  state,
  actions,
  focus,
  displayName,
  text,
}: RecipeBarProps) {
  const {
    workflows = [],
    activeWorkflowId = "text-to-image",
    workflowBusy = false,
    recipes,
    selectedRecipe,
    selectedRecipeId,
    originalRecipeId,
    defaultRecipeId,
    recipeDirty,
    hasUnsavedRecipeChanges,
    busy,
    ready,
    menuOpen,
  } = state;

  const workflowLabels = new Map(workflows.map((wf) => [wf.id, text(wf.label)]));
  const distinctRecipeWorkflows = new Set(
    recipes.map((recipe) => recipe.workflow ?? "text-to-image"),
  );
  const groupRecipes = distinctRecipeWorkflows.size > 1;
  const orderedRecipes = groupRecipes
    ? [...recipes].sort((a, b) => {
        const wa = a.workflow ?? "text-to-image";
        const wb = b.workflow ?? "text-to-image";
        if (wa !== wb) {
          if (wa === activeWorkflowId) return -1;
          if (wb === activeWorkflowId) return 1;
          return wa.localeCompare(wb);
        }
        return a.name.localeCompare(b.name);
      })
    : recipes;

  return (
    <section className="recipe-bar" aria-label={text("Generation recipes")}>
      {workflows.length > 1 && actions.selectWorkflow && (
        <div className="recipe-bar__workflow">
          <div className="recipe-bar__identity">
            <span className="recipe-bar__mark">
              <Layers size={16} aria-hidden="true" />
            </span>
            <div>
              <label htmlFor="studio-workflow">{text("Workflow")}</label>
            </div>
          </div>
          <Select
            id="studio-workflow"
            compact
            disabled={workflowBusy}
            value={activeWorkflowId}
            onChange={actions.selectWorkflow}
            options={workflows.map((wf) => ({
              value: wf.id,
              label: text(wf.label),
            }))}
          />
        </div>
      )}
      <div className="recipe-bar__recipe">
        <div className="recipe-bar__identity">
          <span className="recipe-bar__mark">
            <BookmarkPlus size={16} aria-hidden="true" />
          </span>
          <div>
            <label htmlFor="generation-recipe">{text("Recipe")}</label>
          </div>
        </div>
        <div className="recipe-bar__picker">
          <Select
            id="generation-recipe"
            compact
            disabled={busy || !ready}
            value={selectedRecipeId}
            onChange={actions.selectRecipe}
            placeholder={text("Choose recipe")}
            options={orderedRecipes.map((recipe) => ({
              value: recipe.id,
              label: displayName(recipe),
              group: groupRecipes
                ? (workflowLabels.get(recipe.workflow ?? "text-to-image") ??
                    text("Text to image"))
                : undefined,
              hint:
                recipe.id === originalRecipeId
                  ? text("Built-in recovery point")
                  : recipe.description || text("Saved recipe"),
            }))}
          />
          {selectedRecipe &&
            (!recipeDirty || selectedRecipe.id !== originalRecipeId) && (
              <div
                className="recipe-actions-menu"
                ref={focus.menuRef}
                onBlur={focus.onMenuBlur}
              >
                <button
                  type="button"
                  className="icon-button"
                  ref={focus.menuButtonRef}
                  onClick={actions.toggleMenu}
                  onKeyDown={focus.onMenuButtonKeyDown}
                  disabled={busy || !ready}
                  aria-label={text("More recipe actions")}
                  aria-expanded={menuOpen}
                  aria-haspopup="menu"
                  aria-controls="recipe-actions-menu"
                >
                  <Ellipsis size={17} aria-hidden="true" />
                </button>
                {menuOpen && (
                  <div
                    className="recipe-actions-menu__popover"
                    id="recipe-actions-menu"
                    role="menu"
                    aria-label={text("More recipe actions")}
                  >
                    <button
                      type="button"
                      role="menuitem"
                      onClick={() => actions.openCopyEditor("more")}
                    >
                      <BookmarkPlus size={15} aria-hidden="true" />
                      {text(
                        recipeDirty
                          ? "Save as new recipe"
                          : "Duplicate recipe",
                      )}
                    </button>
                    {!recipeDirty && selectedRecipe.id !== defaultRecipeId && (
                      <button
                        type="button"
                        role="menuitem"
                        onClick={actions.confirmDefault}
                      >
                        <Check size={15} aria-hidden="true" />
                        {text("Set as default")}
                      </button>
                    )}
                    {!recipeDirty &&
                      selectedRecipe.id !== originalRecipeId &&
                      selectedRecipe.id !== defaultRecipeId && (
                        <button
                          type="button"
                          role="menuitem"
                          className="is-danger"
                          onClick={actions.confirmDelete}
                        >
                          <Trash2 size={15} aria-hidden="true" />
                          {text("Delete")}
                        </button>
                      )}
                  </div>
                )}
              </div>
            )}
          {selectedRecipe?.id === defaultRecipeId && (
            <span className="recipe-bar__state" role="status">
              {text("Default")}
            </span>
          )}
          {recipeDirty && (
            <span className="recipe-bar__state is-dirty" role="status">
              {text("Modified")}
            </span>
          )}
          {!selectedRecipe && hasUnsavedRecipeChanges && (
            <span className="recipe-bar__state is-temporary" role="status">
              {text("Temporary")}
            </span>
          )}
        </div>
      </div>
      <div className="recipe-bar__actions">
        {selectedRecipe && recipeDirty && (
          <>
            <button
              type="button"
              className="button button--secondary button--small"
              onClick={actions.discardSelectedChanges}
              disabled={busy || !ready}
            >
              <RotateCcw size={15} aria-hidden="true" />
              {text("Discard changes")}
            </button>
            {selectedRecipe.id !== originalRecipeId && (
              <button
                type="button"
                className="button button--secondary button--small"
                onClick={actions.saveSelectedChanges}
                disabled={busy || !ready}
              >
                <Save size={15} aria-hidden="true" />
                {text("Save changes")}
              </button>
            )}
          </>
        )}
        {!selectedRecipe && hasUnsavedRecipeChanges && (
          <button
            type="button"
            className="button button--secondary button--small"
            onClick={actions.discardTemporaryChanges}
            disabled={busy || !ready}
          >
            <RotateCcw size={15} aria-hidden="true" />
            {text("Discard temporary settings")}
          </button>
        )}
        {((selectedRecipe?.id === originalRecipeId && recipeDirty) ||
          (!selectedRecipe && hasUnsavedRecipeChanges)) && (
          <button
            type="button"
            className="button button--secondary button--small"
            ref={focus.saveButtonRef}
            onClick={() => actions.openCopyEditor()}
            disabled={busy || !ready}
          >
            <BookmarkPlus size={15} aria-hidden="true" />
            {text("Save as new recipe")}
          </button>
        )}
      </div>
    </section>
  );
}
