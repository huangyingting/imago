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
import { Badge, EmptyState, IconButton } from "../../../components/ui";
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
        <div className="flex items-center flex-initial min-w-0 max-w-full max-tablet:w-full">
          <SegmentedControl
            id="studio-workflow"
            className="recipe-bar__mode-tabs max-w-full overflow-x-auto p-0.5 bg-control border border-line rounded-sm max-tablet:w-full scroll-none"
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

      <div className="recipe-bar__controls flex items-center gap-1.5 ml-auto flex-initial min-w-0 max-tablet:relative max-tablet:w-full max-tablet:ml-0">
        <div
          className="recipe-picker relative min-w-0 max-tablet:static max-tablet:flex-auto"
          ref={focus.menuRef}
          onBlur={focus.onMenuBlur}
        >
          <Tooltip label={menuOpen ? "" : triggerTitle} placement="bottom">
            <button
              type="button"
              id="generation-recipe"
              className={`recipe-picker__trigger items-center gap-1.5 min-h-8 max-w-[232px] py-1 px-2.5 rounded-sm font-sans text-xs font-medium cursor-pointer disabled:cursor-not-allowed disabled:opacity-[0.52] max-tablet:w-full max-tablet:max-w-none ${menuOpen ? "is-open" : ""} ${recipeDirty ? "is-dirty" : ""}`}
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
              className="flex-none text-accent-ink"
              aria-hidden="true"
            />
            <span className="u-truncate recipe-picker__label">{triggerLabel}</span>
            {selectedRecipe?.id === defaultRecipeId && (
              <Star
                size={12}
                className="recipe-picker__default-star fill-current flex-none text-amber"
                aria-hidden="true"
              />
            )}
            {recipeDirty && (
              <span
                className="recipe-picker__dirty-dot size-1.5 flex-none rounded-full bg-amber"
                aria-hidden="true"
              />
            )}
            <ChevronDown
              size={14}
              className="recipe-picker__caret flex-none text-muted"
              aria-hidden="true"
            />
            </button>
          </Tooltip>

          {menuOpen && (
            <div
              className="popover-menu top-[calc(100%_+_6px)] right-0 max-tablet:left-0 max-tablet:right-0 absolute flex flex-col w-[min(320px,_calc(100vw_-_24px))] p-1.5 gap-1 max-tablet:w-auto"
              id="recipe-picker-popover"
              role="menu"
              aria-label={text("Generation recipes")}
            >
              {selectedRecipe && recipeDirty && (
                <div className="flex flex-col gap-0.5 pb-[5px] border-b border-b-line">
                  {selectedRecipe.id !== originalRecipeId && (
                    <button
                      type="button"
                      role="menuitem"
                      className="popover-menu__item recipe-picker__action flex-auto is-accent"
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
                    className="popover-menu__item recipe-picker__action flex-auto"
                    onClick={actions.revertSelectedChanges}
                    disabled={busy || !ready}
                  >
                    <RotateCcw size={14} aria-hidden="true" />
                    <span>{text("Revert changes")}</span>
                  </button>
                </div>
              )}

              <div className="flex flex-col gap-[3px]">
                <div className="flex items-center justify-between pt-[3px] px-2 pb-0.5 text-muted text-2xs font-semibold tracking-[0.03em]">
                  <span>
                    {activeWorkflow
                      ? text("{mode} recipes", {
                          mode: text(activeWorkflow.label),
                        })
                      : text("Saved recipes")}
                  </span>
                  {modeUserRecipes.length > 0 && (
                    <span className="font-mono tabular-nums opacity-80">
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
                  <div className="flex flex-col gap-0.5 max-h-[min(280px,_48dvh)] overflow-y-auto [scrollbar-gutter:stable]">
                    {modeUserRecipes.map((recipe) => {
                      const isActive = recipe.id === selectedRecipeId;
                      const isDefault = recipe.id === defaultRecipeId;
                      const name = displayName(recipe);
                      return (
                        <div
                          key={recipe.id}
                          className={`recipe-picker__row flex items-center gap-0.5 rounded-xs ${isActive ? "is-active" : ""}`}
                        >
                          <button
                            type="button"
                            role="menuitem"
                            className="recipe-picker__item focus-visible:outline-2 focus-visible:outline-accent focus-visible:-outline-offset-2 flex items-center gap-[7px] flex-auto min-w-0 min-h-[34px] pt-[5px] pr-1.5 pb-[5px] pl-[7px] bg-transparent border-0 rounded-xs text-ink text-xs text-left cursor-pointer"
                            onClick={() => actions.selectRecipe(recipe.id)}
                            disabled={busy || !ready}
                          >
                            <span
                              className="size-[15px] grid place-items-center flex-none text-accent-ink"
                              aria-hidden="true"
                            >
                              {isActive && <Check size={14} />}
                            </span>
                            <span className="flex flex-col min-w-0 flex-auto gap-px">
                              <span className="recipe-picker__name flex items-center gap-1.5 min-w-0">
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
                                <span className="u-truncate text-muted text-2xs">
                                  {recipe.description}
                                </span>
                              )}
                            </span>
                          </button>

                          <div className="grid grid-cols-[repeat(3,26px)] items-center gap-px pr-1 flex-none">
                            <IconButton
                              variant="quiet"
                              size="xs"
                              tooltipPlacement="top"
                              tooltip={
                                isDefault
                                  ? text("Default")
                                  : text("Set as default")
                              }
                              label={
                                isDefault
                                  ? text("{name} is default", { name })
                                  : text("Set {name} as default", { name })
                              }
                              className={`recipe-picker__row-btn size-[26px] rounded-xs ${isDefault ? "is-starred" : ""}`.trim()}
                              onClick={() => {
                                if (!isDefault) actions.setAsDefault(recipe.id);
                              }}
                              disabled={!ready}
                              aria-pressed={isDefault}
                            >
                              <Star size={13} aria-hidden="true" />
                            </IconButton>
                            <IconButton
                              variant="quiet"
                              size="xs"
                              tooltipPlacement="top"
                              tooltip={text("Rename")}
                              label={text("Rename {name}", { name })}
                              className="recipe-picker__row-btn size-[26px] rounded-xs"
                              onClick={() => actions.openRenameEditor(recipe)}
                              disabled={busy || !ready}
                            >
                              <Pencil size={13} aria-hidden="true" />
                            </IconButton>
                            {!isDefault && (
                              <IconButton
                                variant="quiet"
                                danger
                                size="xs"
                                tooltipPlacement="top"
                                tooltip={text("Delete")}
                                label={text("Delete {name}", { name })}
                                className="recipe-picker__row-btn size-[26px] rounded-xs"
                                onClick={() =>
                                  actions.openDeleteConfirm(recipe)
                                }
                                disabled={busy || !ready}
                              >
                                <Trash2 size={13} aria-hidden="true" />
                              </IconButton>
                            )}
                          </div>
                        </div>
                      );
                    })}
                  </div>
                )}
              </div>

              <div className="flex flex-col gap-0.5 pt-[5px] border-t border-t-line">
                <button
                  type="button"
                  role="menuitem"
                  className="popover-menu__item recipe-picker__action flex-auto"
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
                  <div className="recipe-picker__builtin-row hover:bg-surface-2 focus-within:bg-surface-2 flex items-center gap-0.5 pr-1 rounded-xs">
                    <button
                      type="button"
                      role="menuitem"
                      className={`popover-menu__item recipe-picker__action flex-auto ${modeOriginalRecipe.id === selectedRecipeId ? "is-active" : ""}`.trim()}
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
                    <IconButton
                      variant="quiet"
                      size="xs"
                      tooltipPlacement="top"
                      tooltip={
                        modeOriginalRecipe.id === defaultRecipeId
                          ? text("Default")
                          : text("Set as default")
                      }
                      label={
                        modeOriginalRecipe.id === defaultRecipeId
                          ? text("{name} is default", {
                              name: displayName(modeOriginalRecipe),
                            })
                          : text("Set {name} as default", {
                              name: displayName(modeOriginalRecipe),
                            })
                      }
                      className={`recipe-picker__row-btn size-[26px] rounded-xs ${modeOriginalRecipe.id === defaultRecipeId ? "is-starred" : ""}`.trim()}
                      onClick={() => {
                        if (modeOriginalRecipe.id !== defaultRecipeId) {
                          actions.setAsDefault(modeOriginalRecipe.id);
                        }
                      }}
                      disabled={!ready}
                      aria-pressed={modeOriginalRecipe.id === defaultRecipeId}
                    >
                      <Star size={13} aria-hidden="true" />
                    </IconButton>
                  </div>
                )}
              </div>
            </div>
          )}
        </div>

        <IconButton
          ref={focus.saveButtonRef}
          label={saveButtonLabel}
          className={`recipe-bar__save-btn size-8 flex-none ${canQuickUpdate ? "is-dirty" : ""}`}
          onClick={() => {
            if (canQuickUpdate) {
              void actions.saveSelectedChanges();
            } else {
              actions.openCopyEditor("save");
            }
          }}
          disabled={busy || !ready}
        >
          {canQuickUpdate ? (
            <Save size={15} aria-hidden="true" />
          ) : (
            <BookmarkPlus size={15} aria-hidden="true" />
          )}
        </IconButton>

        {trailing}
      </div>
    </section>
  );
}
