/**
 * Branded entity identifiers.
 *
 * Plain string literals remain assignable for ergonomics in tests and form
 * inputs, while cross-entity mixups (e.g. passing a `JobId` where an
 * `ImageId` is expected) fail at compile time.
 */
export type BrandedId<Kind extends string> = string & {
  readonly __idKind?: Kind;
};

export type ImageId = BrandedId<"image">;
export type JobId = BrandedId<"job">;
export type RecipeId = BrandedId<"recipe">;
export type ComparisonRunId = BrandedId<"comparison_run">;
export type WorkflowTemplateId = BrandedId<"workflow_template">;
export type WorkflowRunId = BrandedId<"workflow_run">;
export type EditSessionId = BrandedId<"edit_session">;
export type EditTurnId = BrandedId<"edit_turn">;

export const asImageId = (id: string): ImageId => id as ImageId;
export const asJobId = (id: string): JobId => id as JobId;
export const asRecipeId = (id: string): RecipeId => id as RecipeId;
export const asEditSessionId = (id: string): EditSessionId => id as EditSessionId;
