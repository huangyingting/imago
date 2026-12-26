import type {
  AppliedGenerationDefaults,
  BulkDeleteResponse,
  ClearedJobsResponse,
  ComparisonOptionsResponse,
  ComparisonRunId,
  ComparisonRunResponse,
  ComparisonPreviewResponse,
  ComparisonExportFormat,
  ComparisonReviewResponse,
  ComparisonReviewUpdate,
  ComparisonSubmission,
  ComparisonsResponse,
  CreateEditSessionRequest,
  EditSessionId,
  EditSessionResponse,
  EditSessionsResponse,
  EditTurnId,
  FavoriteResponse,
  GenerationData,
  GenerationDefaults,
  PromoteEditTurnRequest,
  PromoteEditTurnResponse,
  RetryEditTurnRequest,
  RecipeDraft,
  RecipeId,
  RecipeResponse,
  RecipesResponse,
  ImageFilters,
  ImageDescriptionResponse,
  ImageId,
  ImagesResponse,
  ImageResponse,
  IdentityReferenceResponse,
  IdentityReferencesResponse,
  JobBatchRequest,
  JobBatchResponse,
  JobId,
  JobResponse,
  JobsResponse,
  JobSubmission,
  LorasResponse,
  RegionCapabilitiesResponse,
  RegionDetectRequest,
  RegionDetectResponse,
  RegionRedrawRequest,
  RegionRedrawResponse,
  RegionSaveRequest,
  RegionSaveResponse,
  RegionSegmentRequest,
  RegionSegmentResponse,
  ServiceStatus,
  SaveWorkflowTemplatePreviewRequest,
  SubmitEditTurnRequest,
  SubmitEditTurnResponse,
  WorkflowReferencesFromImagesRequest,
  WorkflowReferencesFromImagesResponse,
  WorkflowRunCancelResponse,
  WorkflowRunExportReferencesRequest,
  WorkflowRunExportReferencesResponse,
  WorkflowRunId,
  WorkflowRunPreviewResponse,
  WorkflowRunPromoteRequest,
  WorkflowRunPromoteResponse,
  WorkflowRunResponse,
  WorkflowRunRetryFailedResponse,
  WorkflowRunRetryRequest,
  WorkflowRunsResponse,
  WorkflowRunSubmission,
  WorkflowTemplateDraft,
  WorkflowTemplateId,
  WorkflowTemplateResponse,
  WorkflowTemplatesResponse,
} from "../types/api";
import { ApiError, errorMessage, isAbortError, parseApiError } from "./apiErrors";
import {
  decodeGenerationDefaults,
  exactSeed,
  parseApiJson,
  serializeExactJson,
  type GenerationDefaultsWire,
} from "./decoders";
import { getActiveQueryClient } from "./queryClient";
import { queryKeys } from "./queryKeys";

export {
  ApiError,
  errorMessage,
  exactSeed,
  isAbortError,
  parseApiError,
  parseApiJson,
  serializeExactJson,
};

/** The error a failed response reports, from its JSON body when it has one. */
async function responseError(response: Response): Promise<ApiError> {
  const text = await response.text();
  let payload: unknown;
  if (text) {
    try {
      payload = parseApiJson(text);
    } catch {
      /* A non-JSON failure still reports through its status. */
    }
  }
  return parseApiError(response.status, response.statusText, payload);
}

async function requestJson<T>(
  path: string,
  init: RequestInit = {},
): Promise<T> {
  const headers = new Headers(init.headers);
  headers.set("Accept", "application/json");

  const response = await fetch(path, {
    ...init,
    headers,
    credentials: "same-origin",
  });
  if (!response.ok) {
    throw await responseError(response);
  }
  const text = await response.text();
  if (!text) {
    return undefined as T;
  }
  try {
    return parseApiJson(text) as T;
  } catch {
    throw new ApiError("The service returned an invalid JSON response.", {
      status: response.status,
      code: "invalid_response",
    });
  }
}

/**
 * Store a response in the active TanStack Query cache while preserving object
 * identity for structurally identical payloads via TanStack Query's structural
 * sharing (`replaceEqualDeep`).
 */
function storeInQueryCache<T>(queryKey: readonly unknown[], nextValue: T): T {
  const client = getActiveQueryClient();
  return client.setQueryData<T>(queryKey, nextValue) ?? nextValue;
}

function readFromQueryCache<T>(queryKey: readonly unknown[]): T | null {
  return getActiveQueryClient().getQueryData<T>(queryKey) ?? null;
}

// Bumped whenever a configuration mutation starts or settles, so a read that
// was in flight across a mutation is retried instead of reporting stale data.
let configurationGeneration = 0;

export function invalidateStudioConfiguration(): void {
  configurationGeneration += 1;
  const client = getActiveQueryClient();
  client.removeQueries({ queryKey: queryKeys.defaults(), exact: true });
  client.removeQueries({ queryKey: queryKeys.recipes(), exact: true });
  client.removeQueries({ queryKey: queryKeys.loras(), exact: true });
  client.removeQueries({ queryKey: queryKeys.comparisons.options(), exact: true });
}

function mutateStudioConfiguration<T>(request: () => Promise<T>): Promise<T> {
  invalidateStudioConfiguration();
  return request().finally(invalidateStudioConfiguration);
}

async function readStudioConfiguration<T>(
  path: string,
  signal?: AbortSignal,
): Promise<T> {
  for (let attempt = 1; ; attempt += 1) {
    const generation = configurationGeneration;
    const response = await requestJson<T>(path, { signal });
    if (generation === configurationGeneration || attempt >= 3) return response;
  }
}

function paginatedPath(
  path: string,
  limit: number,
  cursor?: string | null,
  extra: Record<string, string | undefined> = {},
): string {
  const search = new URLSearchParams({ limit: String(limit) });
  if (cursor) {
    search.set("cursor", cursor);
  }
  Object.entries(extra).forEach(([key, value]) => {
    if (value) {
      search.set(key, value);
    }
  });
  return `${path}?${search.toString()}`;
}

export const api = {
  status(signal?: AbortSignal): Promise<ServiceStatus> {
    return requestJson("/v1/status", { signal });
  },

  comparisons(signal?: AbortSignal): Promise<ComparisonsResponse> {
    return requestJson("/v1/comparisons?limit=100", { signal });
  },

  async comparisonOptions(signal?: AbortSignal): Promise<ComparisonOptionsResponse> {
    const response = await requestJson<ComparisonOptionsResponse>(
      "/v1/comparisons/options",
      { signal },
    );
    return storeInQueryCache(queryKeys.comparisons.options(), response);
  },

  cachedComparisonOptions(): ComparisonOptionsResponse | null {
    return readFromQueryCache<ComparisonOptionsResponse>(
      queryKeys.comparisons.options(),
    );
  },

  async currentComparisonOptions(
    signal?: AbortSignal,
  ): Promise<ComparisonOptionsResponse> {
    return api.cachedComparisonOptions() ?? api.comparisonOptions(signal);
  },

  comparison(
    id: ComparisonRunId,
    signal?: AbortSignal,
  ): Promise<ComparisonRunResponse> {
    return requestJson(`/v1/comparisons/${encodeURIComponent(id)}`, {
      signal,
    });
  },

  renameComparison(
    id: ComparisonRunId,
    name: string,
    signal?: AbortSignal,
  ): Promise<ComparisonRunResponse> {
    return requestJson(`/v1/comparisons/${encodeURIComponent(id)}`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name }),
      signal,
    });
  },

  async deleteComparison(
    id: ComparisonRunId,
    signal?: AbortSignal,
  ): Promise<void> {
    await requestJson<undefined>(
      `/v1/comparisons/${encodeURIComponent(id)}`,
      { method: "DELETE", signal },
    );
  },

  createComparison(
    payload: ComparisonSubmission,
    signal?: AbortSignal,
  ): Promise<ComparisonRunResponse> {
    return requestJson("/v1/comparisons", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: serializeExactJson(payload),
      signal,
    });
  },

  previewComparison(
    payload: ComparisonSubmission,
    signal?: AbortSignal,
  ): Promise<ComparisonPreviewResponse> {
    return requestJson("/v1/comparisons/preview", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: serializeExactJson(payload),
      signal,
    });
  },

  saveComparisonReview(
    id: ComparisonRunId,
    review: ComparisonReviewUpdate,
    signal?: AbortSignal,
  ): Promise<ComparisonReviewResponse> {
    return requestJson(
      `/v1/comparisons/${encodeURIComponent(id)}/review`,
      {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(review),
        signal,
      },
    );
  },

  async exportComparison(
    id: ComparisonRunId,
    format: ComparisonExportFormat,
    signal?: AbortSignal,
  ): Promise<Blob> {
    const search = new URLSearchParams({ format });
    const response = await fetch(
      `/v1/comparisons/${encodeURIComponent(id)}/export?${search.toString()}`,
      {
        headers: { Accept: format === "json" ? "application/json" : "text/markdown" },
        credentials: "same-origin",
        signal,
      },
    );
    if (!response.ok) {
      throw await responseError(response);
    }
    return response.blob();
  },

  /** Unchanged responses keep the previously returned object identity. */
  async defaults(signal?: AbortSignal): Promise<GenerationDefaults> {
    const raw = await readStudioConfiguration<GenerationDefaultsWire>(
      "/v1/defaults",
      signal,
    );
    const hydrated = decodeGenerationDefaults(raw);
    return storeInQueryCache(queryKeys.defaults(), hydrated);
  },

  cachedDefaults(): GenerationDefaults | null {
    return readFromQueryCache<GenerationDefaults>(queryKeys.defaults());
  },

  /** The defaults already loaded, or loaded now. */
  async currentDefaults(signal?: AbortSignal): Promise<GenerationDefaults> {
    return api.cachedDefaults() ?? api.defaults(signal);
  },

  async loras(signal?: AbortSignal): Promise<LorasResponse> {
    const response = await readStudioConfiguration<LorasResponse>(
      "/v1/loras",
      signal,
    );
    return storeInQueryCache(queryKeys.loras(), response);
  },

  cachedLoras(): LorasResponse | null {
    return readFromQueryCache<LorasResponse>(queryKeys.loras());
  },

  async setDefaultRecipe(
    recipeId: RecipeId,
    signal?: AbortSignal,
  ): Promise<AppliedGenerationDefaults> {
    const raw = await mutateStudioConfiguration(() =>
      requestJson<GenerationDefaultsWire>("/v1/defaults", {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: serializeExactJson({ recipe_id: recipeId }),
        signal,
      }),
    );
    const hydrated = decodeGenerationDefaults(raw);
    return storeInQueryCache(queryKeys.defaults(), hydrated);
  },

  async recipes(signal?: AbortSignal): Promise<RecipesResponse> {
    const response = await readStudioConfiguration<RecipesResponse>(
      "/v1/recipes",
      signal,
    );
    return storeInQueryCache(queryKeys.recipes(), response);
  },

  cachedRecipes(): RecipesResponse | null {
    return readFromQueryCache<RecipesResponse>(queryKeys.recipes());
  },

  createRecipe(
    recipe: RecipeDraft,
    signal?: AbortSignal,
  ): Promise<RecipeResponse> {
    return mutateStudioConfiguration(() => requestJson("/v1/recipes", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: serializeExactJson(recipe),
      signal,
    }));
  },

  updateRecipe(
    id: RecipeId,
    recipe: RecipeDraft,
    signal?: AbortSignal,
  ): Promise<RecipeResponse> {
    return mutateStudioConfiguration(() => requestJson(`/v1/recipes/${encodeURIComponent(id)}`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: serializeExactJson(recipe),
      signal,
    }));
  },

  async deleteRecipe(id: RecipeId, signal?: AbortSignal): Promise<void> {
    await mutateStudioConfiguration(() => requestJson<undefined>(
      `/v1/recipes/${encodeURIComponent(id)}`,
      { method: "DELETE", signal },
    ));
  },

  submitJob(
    payload: JobSubmission,
    signal?: AbortSignal,
  ): Promise<JobResponse> {
    return requestJson("/v1/jobs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: serializeExactJson(payload),
      signal,
    });
  },

  submitJobsBatch(
    payload: JobBatchRequest,
    signal?: AbortSignal,
  ): Promise<JobBatchResponse> {
    return requestJson("/v1/jobs/batch", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: serializeExactJson(payload),
      signal,
    });
  },

  uploadEditReference(image: Blob, kind: "source" | "mask", signal?: AbortSignal): Promise<IdentityReferenceResponse> {
    return requestJson(`/v1/edit-references?kind=${kind}`, { method: "POST", headers: { "Content-Type": image.type }, body: image, signal });
  },

  /** Uploads a style or structure reference into the reference store. */
  uploadReferenceImage(
    image: Blob,
    signal?: AbortSignal,
  ): Promise<IdentityReferenceResponse> {
    return requestJson("/v1/identity-references", {
      method: "POST",
      headers: { "Content-Type": image.type },
      body: image,
      signal,
    });
  },

  identityReferences(
    signal?: AbortSignal,
  ): Promise<IdentityReferencesResponse> {
    return requestJson("/v1/identity-references", { signal });
  },

  jobs(
    limit = 50,
    cursor?: string | null,
    signal?: AbortSignal,
  ): Promise<JobsResponse> {
    return requestJson(paginatedPath("/v1/jobs", limit, cursor), {
      signal,
    });
  },

  promoteJob(
    id: JobId,
    enhancement?: Record<string, unknown>,
    signal?: AbortSignal,
  ): Promise<JobResponse> {
    return requestJson(`/v1/jobs/${encodeURIComponent(id)}/promote`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(enhancement ? { enhancement } : {}),
      signal,
    });
  },

  pauseSource(paused: boolean, signal?: AbortSignal): Promise<{source_paused:boolean}> {
    return requestJson(`/v1/source/${paused ? "pause" : "resume"}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: "{}",
      signal,
    });
  },

  async cancelJob(id: JobId, signal?: AbortSignal): Promise<void> {
    await requestJson<undefined>(`/v1/jobs/${encodeURIComponent(id)}`, {
      method: "DELETE",
      signal,
    });
  },

  clearQueuedJobs(signal?: AbortSignal): Promise<ClearedJobsResponse> {
    return requestJson("/v1/jobs?state=queued", {
      method: "DELETE",
      signal,
    });
  },

  images(
    limit = 50,
    cursor?: string | null,
    signal?: AbortSignal,
    filters: ImageFilters = {},
  ): Promise<ImagesResponse> {
    return requestJson(
      paginatedPath("/v1/images", limit, cursor, {
        q: filters.query?.trim() || undefined,
        origin: filters.origin,
        favorite: filters.favorite ? "true" : undefined,
      }),
      { signal },
    );
  },

  setFavorite(
    imageId: ImageId,
    favorite: boolean,
    signal?: AbortSignal,
  ): Promise<FavoriteResponse> {
    return requestJson(`/v1/images/${encodeURIComponent(imageId)}/favorite`, {
      method: favorite ? "PUT" : "DELETE",
      signal,
    });
  },

  resolveImage(
    path: string,
    signal?: AbortSignal,
  ): Promise<ImageResponse> {
    const search = new URLSearchParams({ path });
    return requestJson(`/v1/images/resolve?${search.toString()}`, { signal });
  },

  describeImage(
    image: Blob,
    signal?: AbortSignal,
  ): Promise<ImageDescriptionResponse> {
    return requestJson("/v1/images/describe", {
      method: "POST",
      headers: { "Content-Type": image.type },
      body: image,
      signal,
    });
  },

  describeCatalogImage(
    id: ImageId,
    signal?: AbortSignal,
  ): Promise<ImageDescriptionResponse> {
    return requestJson(
      `/v1/images/${encodeURIComponent(id)}/describe`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal,
      },
    );
  },

  generationData(
    url: string,
    signal?: AbortSignal,
  ): Promise<GenerationData> {
    return requestJson(url, { signal });
  },

  async deleteImage(id: ImageId, signal?: AbortSignal): Promise<void> {
    await requestJson<undefined>(
      `/v1/images/${encodeURIComponent(id)}`,
      {
        method: "DELETE",
        signal,
      },
    );
  },

  deleteImages(
    ids: ImageId[],
    signal?: AbortSignal,
  ): Promise<BulkDeleteResponse> {
    return requestJson("/v1/images/delete", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ids }),
      signal,
    });
  },

  async archiveImages(ids: ImageId[], signal?: AbortSignal): Promise<Blob> {
    const response = await fetch("/v1/images/archive", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ids }),
      credentials: "same-origin",
      signal,
    });
    if (!response.ok) {
      throw await responseError(response);
    }
    return response.blob();
  },

  workflowTemplates(signal?: AbortSignal): Promise<WorkflowTemplatesResponse> {
    return requestJson("/v1/workflow-templates", { signal });
  },

  createWorkflowTemplate(
    draft: WorkflowTemplateDraft,
    signal?: AbortSignal,
  ): Promise<WorkflowTemplateResponse> {
    return requestJson("/v1/workflow-templates", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: serializeExactJson(draft),
      signal,
    });
  },

  updateWorkflowTemplate(
    id: WorkflowTemplateId,
    draft: WorkflowTemplateDraft,
    signal?: AbortSignal,
  ): Promise<WorkflowTemplateResponse> {
    return requestJson(`/v1/workflow-templates/${encodeURIComponent(id)}`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: serializeExactJson(draft),
      signal,
    });
  },

  async deleteWorkflowTemplate(
    id: WorkflowTemplateId,
    signal?: AbortSignal,
  ): Promise<void> {
    await requestJson<undefined>(
      `/v1/workflow-templates/${encodeURIComponent(id)}`,
      { method: "DELETE", signal },
    );
  },

  saveWorkflowTemplatePreview(
    id: WorkflowTemplateId,
    payload: SaveWorkflowTemplatePreviewRequest,
    signal?: AbortSignal,
  ): Promise<WorkflowTemplateResponse> {
    return requestJson(
      `/v1/workflow-templates/${encodeURIComponent(id)}/preview`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: serializeExactJson(payload),
        signal,
      },
    );
  },

  workflowRuns(
    limit = 30,
    signal?: AbortSignal,
  ): Promise<WorkflowRunsResponse> {
    return requestJson(`/v1/workflow-runs?limit=${limit}`, { signal });
  },

  workflowRun(
    id: WorkflowRunId,
    signal?: AbortSignal,
  ): Promise<WorkflowRunResponse> {
    return requestJson(`/v1/workflow-runs/${encodeURIComponent(id)}`, {
      signal,
    });
  },

  previewWorkflowRun(
    payload: WorkflowRunSubmission,
    signal?: AbortSignal,
  ): Promise<WorkflowRunPreviewResponse> {
    return requestJson("/v1/workflow-runs/preview", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: serializeExactJson(payload),
      signal,
    });
  },

  createWorkflowRun(
    payload: WorkflowRunSubmission,
    signal?: AbortSignal,
  ): Promise<WorkflowRunResponse> {
    return requestJson("/v1/workflow-runs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: serializeExactJson(payload),
      signal,
    });
  },

  retryWorkflowRunItem(
    runId: WorkflowRunId,
    index: number,
    payload: WorkflowRunRetryRequest = {},
    signal?: AbortSignal,
  ): Promise<WorkflowRunResponse> {
    return requestJson(
      `/v1/workflow-runs/${encodeURIComponent(runId)}/items/${index}/retry`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: serializeExactJson(payload),
        signal,
      },
    );
  },

  cancelWorkflowRun(
    runId: WorkflowRunId,
    signal?: AbortSignal,
  ): Promise<WorkflowRunCancelResponse> {
    return requestJson(
      `/v1/workflow-runs/${encodeURIComponent(runId)}/cancel`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: "{}",
        signal,
      },
    );
  },

  exportWorkflowRunReferences(
    runId: WorkflowRunId,
    payload: WorkflowRunExportReferencesRequest = {},
    signal?: AbortSignal,
  ): Promise<WorkflowRunExportReferencesResponse> {
    return requestJson(
      `/v1/workflow-runs/${encodeURIComponent(runId)}/export-references`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: serializeExactJson(payload),
        signal,
      },
    );
  },

  importCatalogImagesAsReferences(
    payload: WorkflowReferencesFromImagesRequest,
    signal?: AbortSignal,
  ): Promise<WorkflowReferencesFromImagesResponse> {
    return requestJson("/v1/workflow-references/from-images", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: serializeExactJson(payload),
      signal,
    });
  },

  async deleteWorkflowRun(
    runId: WorkflowRunId,
    signal?: AbortSignal,
  ): Promise<void> {
    await requestJson<undefined>(
      `/v1/workflow-runs/${encodeURIComponent(runId)}`,
      { method: "DELETE", signal },
    );
  },

  promoteWorkflowRun(
    runId: WorkflowRunId,
    payload: WorkflowRunPromoteRequest = {},
    signal?: AbortSignal,
  ): Promise<WorkflowRunPromoteResponse> {
    return requestJson(
      `/v1/workflow-runs/${encodeURIComponent(runId)}/promote`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: serializeExactJson(payload),
        signal,
      },
    );
  },

  retryFailedWorkflowRun(
    runId: WorkflowRunId,
    signal?: AbortSignal,
  ): Promise<WorkflowRunRetryFailedResponse> {
    return requestJson(
      `/v1/workflow-runs/${encodeURIComponent(runId)}/retry-failed`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: "{}",
        signal,
      },
    );
  },

  editSessions(
    limit = 40,
    signal?: AbortSignal,
  ): Promise<EditSessionsResponse> {
    return requestJson(`/v1/edit-sessions?limit=${limit}`, { signal });
  },

  editSession(
    id: EditSessionId,
    signal?: AbortSignal,
  ): Promise<EditSessionResponse> {
    return requestJson(`/v1/edit-sessions/${encodeURIComponent(id)}`, {
      signal,
    });
  },

  createEditSession(
    payload: CreateEditSessionRequest,
    signal?: AbortSignal,
  ): Promise<EditSessionResponse> {
    return requestJson("/v1/edit-sessions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: serializeExactJson(payload),
      signal,
    });
  },

  submitEditTurn(
    sessionId: EditSessionId,
    payload: SubmitEditTurnRequest,
    signal?: AbortSignal,
  ): Promise<SubmitEditTurnResponse> {
    return requestJson(
      `/v1/edit-sessions/${encodeURIComponent(sessionId)}/turns`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: serializeExactJson(payload),
        signal,
      },
    );
  },

  promoteEditTurn(
    sessionId: EditSessionId,
    turnId: EditTurnId,
    payload: PromoteEditTurnRequest = {},
    signal?: AbortSignal,
  ): Promise<PromoteEditTurnResponse> {
    return requestJson(
      `/v1/edit-sessions/${encodeURIComponent(sessionId)}/turns/${encodeURIComponent(turnId)}/promote`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: serializeExactJson(payload),
        signal,
      },
    );
  },

  retryEditTurn(
    sessionId: EditSessionId,
    turnId: EditTurnId,
    payload: RetryEditTurnRequest = {},
    signal?: AbortSignal,
  ): Promise<SubmitEditTurnResponse> {
    return requestJson(
      `/v1/edit-sessions/${encodeURIComponent(sessionId)}/turns/${encodeURIComponent(turnId)}/retry`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: serializeExactJson(payload),
        signal,
      },
    );
  },

  renameEditSession(
    sessionId: EditSessionId,
    title: string,
    signal?: AbortSignal,
  ): Promise<EditSessionResponse> {
    return requestJson(`/v1/edit-sessions/${encodeURIComponent(sessionId)}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ title }),
      signal,
    });
  },

  async deleteEditSession(
    sessionId: EditSessionId,
    signal?: AbortSignal,
  ): Promise<void> {
    await requestJson<undefined>(
      `/v1/edit-sessions/${encodeURIComponent(sessionId)}`,
      { method: "DELETE", signal },
    );
  },

  deleteEditTurn(
    sessionId: EditSessionId,
    turnId: EditTurnId,
    signal?: AbortSignal,
  ): Promise<EditSessionResponse> {
    return requestJson(
      `/v1/edit-sessions/${encodeURIComponent(sessionId)}/turns/${encodeURIComponent(turnId)}`,
      { method: "DELETE", signal },
    );
  },

  regionCapabilities(
    signal?: AbortSignal,
  ): Promise<RegionCapabilitiesResponse> {
    return requestJson("/v1/regions/capabilities", { signal });
  },

  detectRegions(
    payload: RegionDetectRequest,
    signal?: AbortSignal,
  ): Promise<RegionDetectResponse> {
    return requestJson("/v1/regions/detect", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      signal,
    });
  },

  segmentRegion(
    payload: RegionSegmentRequest,
    signal?: AbortSignal,
  ): Promise<RegionSegmentResponse> {
    return requestJson("/v1/regions/segment", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      signal,
    });
  },

  redrawRegions(
    payload: RegionRedrawRequest,
    signal?: AbortSignal,
  ): Promise<RegionRedrawResponse> {
    return requestJson("/v1/regions/redraw", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: serializeExactJson(payload),
      signal,
    });
  },

  saveRedraw(
    payload: RegionSaveRequest,
    signal?: AbortSignal,
  ): Promise<RegionSaveResponse> {
    return requestJson("/v1/regions/save", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      signal,
    });
  },
};
