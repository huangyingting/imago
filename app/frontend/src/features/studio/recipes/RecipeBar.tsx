import {
  Bookmark,
  BookmarkPlus,
  Check,
  ChevronDown,
  Pencil,
  RotateCcw,
  Save,
  Star,
  Trash2,
} from "lucide-react";
import type {
  FocusEventHandler,
  KeyboardEventHandler,
  ReactNode,
  RefObject,
} from "react";

import { SegmentedControl } from "../../../components/SegmentedControl";
import { Tooltip } from "../../../components/Tooltip";
import { Badge, EmptyState } from "../../../components/ui";
import type { Recipe, StudioWorkflowDefinition } from "../../../types/api";
import { recipeWorkflowId } from "../domain/presentation";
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
  busy: boolean;
  ready: boolean;
  menuOpen: boolean;
}

export interface RecipeBarActions {
  selectWorkflow?: (workflowId: string) => void;
  selectRecipe: (recipeId: string) => void;
  toggleMenu: () => void;
  openCopyEditor: (returnTarget?: "save" | "more") => void;
  openRenameEditor: (recipe: Recipe) => void;
  setAsDefault: (recipeId: string) => void;
  openDeleteConfirm: (recipe: Recipe) => void;
  revertSelectedChanges: () => void;
  saveSelectedChanges: () => void | Promise<boolean>;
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
  trailing?: ReactNode;
  text: ComposerTranslate;
}

export function RecipeBar({
  state,
  actions,
  focus,
  displayName,
  trailing,
  text,
}: RecipeBarProps) {
  const {
    workflows = [],
    activeWorkflowId,
    workflowBusy = false,
    recipes,
    selectedRecipe,
    selectedRecipeId,
    originalRecipeId,
    defaultRecipeId,
    recipeDirty,
    busy,
    ready,
    menuOpen,
  } = state;

  const activeWorkflow = workflows.find((wf) => wf.id === activeWorkflowId) ?? null;
  const fallbackWorkflowId = workflows[0]?.id ?? "text-to-image";
  const modeRecipes = activeWorkflowId
    ? recipes.filter(
        (recipe) => recipeWorkflowId(recipe, fallbackWorkflowId) === activeWorkflowId,
      )
    : recipes;
  const modeUserRecipes = modeRecipes.filter(
    (recipe) => recipe.id !== originalRecipeId,
  );
  const modeOriginalRecipe =
    modeRecipes.find((recipe) => recipe.id === originalRecipeId) ?? null;

  const canQuickUpdate = Boolean(
    selectedRecipe && recipeDirty && selectedRecipe.id !== originalRecipeId,
  );
  const triggerLabel = selectedRecipe
    ? displayName(selectedRecipe)
    : text("No recipe");
  const triggerTitle =
    selectedRecipe && recipeDirty
      ? text("{name} (modified)", { name: triggerLabel })
      : triggerLabel;
  const saveButtonLabel = canQuickUpdate && selectedRecipe
    ? text("Save changes to {name}", { name: displayName(selectedRecipe) })
    : text("Save as new recipe");

  return (
    <section className="recipe-bar" aria-label={text("Generation recipes")}>
      {workflows.length > 1 && actions.selectWorkflow && (
        <div className="recipe-bar__modes">
          <SegmentedControl
            id="studio-workflow"
            className="recipe-bar__mode-tabs scroll-none"
            ariaLabel={text("Creation mode")}
            disabled={workflowBusy}
            value={activeWorkflowId ?? ""}
            onChange={actions.selectWorkflow}
            options={workflows.map((wf) => ({
              id: wf.id,
              label: text(wf.label),
            }))}
          />
        </div>
      )}

      <div className="recipe-bar__controls">
        <div
          className="recipe-picker"
          ref={focus.menuRef}
          onBlur={focus.onMenuBlur}
        >
          <Tooltip label={menuOpen ? "" : triggerTitle} placement="bottom">
            <button
              type="button"
              id="generation-recipe"
              className={`recipe-picker__trigger ${menuOpen ? "is-open" : ""} ${recipeDirty ? "is-dirty" : ""}`}
              ref={focus.menuButtonRef}
              onClick={actions.toggleMenu}
              onKeyDown={focus.onMenuButtonKeyDown}
              disabled={busy || !ready}
              aria-label={`${text("Recipe")}: ${triggerTitle}`}
              aria-expanded={menuOpen}
              aria-haspopup="menu"
              aria-controls="recipe-picker-popover"
            >
            <Bookmark
              size={14}
              className="recipe-picker__icon"
              aria-hidden="true"
            />
            <span className="u-truncate recipe-picker__label">{triggerLabel}</span>
            {selectedRecipe?.id === defaultRecipeId && (
              <Star
                size={12}
                className="recipe-picker__default-star"
                aria-hidden="true"
              />
            )}
            {recipeDirty && (
              <span
                className="recipe-picker__dirty-dot"
                aria-hidden="true"
              />
            )}
            <ChevronDown
              size={14}
              className="recipe-picker__caret"
              aria-hidden="true"
            />
            </button>
          </Tooltip>

          {menuOpen && (
            <div
              className="popover-menu recipe-picker__popover"
              id="recipe-picker-popover"
              role="menu"
              aria-label={text("Generation recipes")}
            >
              {selectedRecipe && recipeDirty && (
                <div className="recipe-picker__dirty-bar">
                  {selectedRecipe.id !== originalRecipeId && (
                    <button
                      type="button"
                      role="menuitem"
                      className="popover-menu__item recipe-picker__action is-accent"
                      onClick={() => void actions.saveSelectedChanges()}
                      disabled={busy || !ready}
                    >
                      <Save size={14} aria-hidden="true" />
                      <span>
                        {text("Update {name}", {
                          name: displayName(selectedRecipe),
                        })}
                      </span>
                    </button>
                  )}
                  <button
                    type="button"
                    role="menuitem"
                    className="popover-menu__item recipe-picker__action"
                    onClick={actions.revertSelectedChanges}
                    disabled={busy || !ready}
                  >
                    <RotateCcw size={14} aria-hidden="true" />
                    <span>{text("Revert changes")}</span>
                  </button>
                </div>
              )}

              <div className="recipe-picker__section">
                <div className="recipe-picker__section-header">
                  <span>
                    {activeWorkflow
                      ? text("{mode} recipes", {
                          mode: text(activeWorkflow.label),
                        })
                      : text("Saved recipes")}
                  </span>
                  {modeUserRecipes.length > 0 && (
                    <span className="recipe-picker__count">
                      {modeUserRecipes.length}
                    </span>
                  )}
                </div>

                {modeUserRecipes.length === 0 ? (
                  <EmptyState
                    as="div"
                    inline
                    description={text("No saved recipes for this mode yet.")}
                  />
                ) : (
                  <div className="recipe-picker__list">
                    {modeUserRecipes.map((recipe) => {
                      const isActive = recipe.id === selectedRecipeId;
                      const isDefault = recipe.id === defaultRecipeId;
                      const name = displayName(recipe);
                      return (
                        <div
                          key={recipe.id}
                          className={`recipe-picker__row ${isActive ? "is-active" : ""}`}
                        >
                          <button
                            type="button"
                            role="menuitem"
                            className="recipe-picker__item"
                            onClick={() => actions.selectRecipe(recipe.id)}
                            disabled={busy || !ready}
                          >
                            <span
                              className="recipe-picker__check"
                              aria-hidden="true"
                            >
                              {isActive && <Check size={14} />}
                            </span>
                            <span className="recipe-picker__text">
                              <span className="recipe-picker__name">
                                <span className="u-truncate recipe-picker__name-text">
                                  {name}
                                </span>
                                {isDefault && (
                                  <Badge tone="teal" mono>
                                    {text("Default")}
                                  </Badge>
                                )}
                              </span>
                              {recipe.description && (
                                <span className="u-truncate recipe-picker__desc">
                                  {recipe.description}
                                </span>
                              )}
                            </span>
                          </button>

                          <div className="recipe-picker__row-actions">
                            <Tooltip
                              label={
                                isDefault
                                  ? text("Default")
                                  : text("Set as default")
                              }
                              placement="top"
                            >
                              <button
                                type="button"
                                className={`icon-button icon-button--quiet icon-button--xs recipe-picker__row-btn ${isDefault ? "is-starred" : ""}`.trim()}
                                onClick={() => {
                                  if (!isDefault) actions.setAsDefault(recipe.id);
                                }}
                                disabled={!ready}
                                aria-pressed={isDefault}
                                aria-label={
                                  isDefault
                                    ? text("{name} is default", { name })
                                    : text("Set {name} as default", { name })
                                }
                              >
                                <Star size={13} aria-hidden="true" />
                              </button>
                            </Tooltip>
                            <Tooltip label={text("Rename")} placement="top">
                              <button
                                type="button"
                                className="icon-button icon-button--quiet icon-button--xs recipe-picker__row-btn"
                                onClick={() => actions.openRenameEditor(recipe)}
                                disabled={busy || !ready}
                                aria-label={text("Rename {name}", { name })}
                              >
                                <Pencil size={13} aria-hidden="true" />
                              </button>
                            </Tooltip>
                            {!isDefault && (
                              <Tooltip label={text("Delete")} placement="top">
                                <button
                                  type="button"
                                  className="icon-button icon-button--quiet icon-button--xs icon-button--danger recipe-picker__row-btn"
                                  onClick={() =>
                                    actions.openDeleteConfirm(recipe)
                                  }
                                  disabled={busy || !ready}
                                  aria-label={text("Delete {name}", { name })}
                                >
                                  <Trash2 size={13} aria-hidden="true" />
                                </button>
                              </Tooltip>
                            )}
                          </div>
                        </div>
                      );
                    })}
                  </div>
                )}
              </div>

              <div className="recipe-picker__footer">
                <button
                  type="button"
                  role="menuitem"
                  className="popover-menu__item recipe-picker__action"
                  onClick={() => actions.openCopyEditor("more")}
                  disabled={busy || !ready}
                >
                  <BookmarkPlus size={14} aria-hidden="true" />
                  <span>
                    {text(
                      selectedRecipe && !recipeDirty
                        ? "Duplicate recipe"
                        : "Save as new recipe",
                    )}
                  </span>
                </button>
                {modeOriginalRecipe && (
                  <div className="recipe-picker__builtin-row">
                    <button
                      type="button"
                      role="menuitem"
                      className={`popover-menu__item recipe-picker__action ${modeOriginalRecipe.id === selectedRecipeId ? "is-active" : ""}`.trim()}
                      onClick={() =>
                        actions.selectRecipe(modeOriginalRecipe.id)
                      }
                      disabled={busy || !ready}
                    >
                      <RotateCcw size={14} aria-hidden="true" />
                      <span>{text("Reset to built-in defaults")}</span>
                      {modeOriginalRecipe.id === defaultRecipeId && (
                        <Badge tone="teal" mono>
                          {text("Default")}
                        </Badge>
                      )}
                    </button>
                    <Tooltip
                      label={
                        modeOriginalRecipe.id === defaultRecipeId
                          ? text("Default")
                          : text("Set as default")
                      }
                      placement="top"
                    >
                      <button
                        type="button"
                        className={`icon-button icon-button--quiet icon-button--xs recipe-picker__row-btn ${modeOriginalRecipe.id === defaultRecipeId ? "is-starred" : ""}`.trim()}
                        onClick={() => {
                          if (modeOriginalRecipe.id !== defaultRecipeId) {
                            actions.setAsDefault(modeOriginalRecipe.id);
                          }
                        }}
                        disabled={!ready}
                        aria-pressed={modeOriginalRecipe.id === defaultRecipeId}
                        aria-label={
                          modeOriginalRecipe.id === defaultRecipeId
                            ? text("{name} is default", {
                                name: displayName(modeOriginalRecipe),
                              })
                            : text("Set {name} as default", {
                                name: displayName(modeOriginalRecipe),
                              })
                        }
                      >
                        <Star size={13} aria-hidden="true" />
                      </button>
                    </Tooltip>
                  </div>
                )}
              </div>
            </div>
          )}
        </div>

        <Tooltip label={saveButtonLabel} placement="bottom">
          <button
            type="button"
            className={`icon-button recipe-bar__save-btn ${canQuickUpdate ? "is-dirty" : ""}`}
            ref={focus.saveButtonRef}
            onClick={() => {
              if (canQuickUpdate) {
                void actions.saveSelectedChanges();
              } else {
                actions.openCopyEditor("save");
              }
            }}
            disabled={busy || !ready}
            aria-label={saveButtonLabel}
          >
            {canQuickUpdate ? (
              <Save size={15} aria-hidden="true" />
            ) : (
              <BookmarkPlus size={15} aria-hidden="true" />
            )}
          </button>
        </Tooltip>

        {trailing}
      </div>
    </section>
  );
}
