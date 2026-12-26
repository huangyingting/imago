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
export type ReferenceId = BrandedId<"reference">;
export type PreviewId = BrandedId<"preview">;

export const asImageId = (id: string): ImageId => id as ImageId;
export const asJobId = (id: string): JobId => id as JobId;
export const asRecipeId = (id: string): RecipeId => id as RecipeId;
export const asComparisonRunId = (id: string): ComparisonRunId => id as ComparisonRunId;
export const asWorkflowTemplateId = (id: string): WorkflowTemplateId => id as WorkflowTemplateId;
export const asWorkflowRunId = (id: string): WorkflowRunId => id as WorkflowRunId;
export const asEditSessionId = (id: string): EditSessionId => id as EditSessionId;
export const asEditTurnId = (id: string): EditTurnId => id as EditTurnId;
export const asReferenceId = (id: string): ReferenceId => id as ReferenceId;
export const asPreviewId = (id: string): PreviewId => id as PreviewId;
