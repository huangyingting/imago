import type {
  AppliedGenerationDefaults,
  BulkDeleteResponse,
  ClearedJobsResponse,
  ComparisonOptionsResponse,
  ComparisonRunResponse,
  ComparisonPreviewResponse,
  ComparisonExportFormat,
  ComparisonReviewResponse,
  ComparisonReviewUpdate,
  ComparisonSubmission,
  ComparisonsResponse,
  CreateEditSessionRequest,
  EditSessionResponse,
  EditSessionsResponse,
  FavoriteResponse,
  GenerationData,
  GenerationDefaults,
  PromoteEditTurnRequest,
  PromoteEditTurnResponse,
  RetryEditTurnRequest,
  RecipeDraft,
  RecipeResponse,
  RecipesResponse,
  ImageFilters,
  ImageDescriptionResponse,
  ImagesResponse,
  ImageResponse,
  IdentityReferenceResponse,
  IdentityReferencesResponse,
  JobBatchRequest,
  JobBatchResponse,
  JobResponse,
  JobsResponse,
  JobSubmission,
  LorasResponse,
  ModelBackend,
  ModelBackendRef,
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
  WorkflowRunPreviewResponse,
  WorkflowRunPromoteRequest,
  WorkflowRunPromoteResponse,
  WorkflowRunResponse,
  WorkflowRunRetryFailedResponse,
  WorkflowRunRetryRequest,
  WorkflowRunsResponse,
  WorkflowRunSubmission,
  WorkflowTemplateDraft,
  WorkflowTemplateResponse,
  WorkflowTemplatesResponse,
} from "../types/api";
import { registerServiceTranslations, translate } from "../i18n";

interface ApiErrorPayload {
  error?: {
    code?: unknown;
    message?: unknown;
  };
}

export class ApiError extends Error {
  readonly status: number;
  readonly code: string;
  readonly payload: unknown;

  constructor(
    message: string,
    options: {
      status: number;
      code: string;
      payload?: unknown;
    },
  ) {
    super(message);
    this.name = "ApiError";
    this.status = options.status;
    this.code = options.code;
    this.payload = options.payload;
  }
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

export function parseApiError(
  status: number,
  statusText: string,
  payload: unknown,
): ApiError {
  const body = isRecord(payload) ? (payload as ApiErrorPayload) : undefined;
  const nested = body?.error;
  const code =
    nested && typeof nested.code === "string" && nested.code.trim()
      ? nested.code
      : "http_error";
  const message =
    nested && typeof nested.message === "string" && nested.message.trim()
      ? nested.message
      : statusText || `Request failed with status ${status}`;

  return new ApiError(message, { status, code, payload });
}

export function errorMessage(error: unknown, locale = "en-US"): string {
  if (error instanceof ApiError) {
    return error.message;
  }
  if (error instanceof Error && error.message) {
    return error.message;
  }
  return translate(
    locale.toLowerCase().startsWith("zh") ? "zh-CN" : "en-US",
    "Something went wrong. Please try again.",
  );
}

function preserveLargeSeedIntegers(text: string): string {
  let output = "";
  let cursor = 0;

  while (cursor < text.length) {
    if (text[cursor] !== '"') {
      output += text[cursor];
      cursor += 1;
      continue;
    }

    const stringStart = cursor;
    cursor += 1;
    while (cursor < text.length) {
      if (text[cursor] === "\\") {
        cursor += 2;
      } else if (text[cursor] === '"') {
        cursor += 1;
        break;
      } else {
        cursor += 1;
      }
    }
    const token = text.slice(stringStart, cursor);
    output += token;
    if (token !== '"seed"') {
      continue;
    }

    let valueStart = cursor;
    while (/\s/.test(text[valueStart] ?? "")) {
      valueStart += 1;
    }
    if (text[valueStart] !== ":") {
      continue;
    }
    valueStart += 1;
    while (/\s/.test(text[valueStart] ?? "")) {
      valueStart += 1;
    }

    let valueEnd = valueStart;
    while (/\d/.test(text[valueEnd] ?? "")) {
      valueEnd += 1;
    }
    if (valueEnd === valueStart || /[.eE]/.test(text[valueEnd] ?? "")) {
      continue;
    }

    const integer = text.slice(valueStart, valueEnd);
    if (integer.length < 16 || BigInt(integer) <= BigInt(Number.MAX_SAFE_INTEGER)) {
      continue;
    }
    output += text.slice(cursor, valueStart);
    output += `"${integer}"`;
    cursor = valueEnd;
  }

  return output;
}

/**
 * A seed exactly as a 64-bit integer: typed digits, or a seed the API
 * returned (which ``parseApiJson`` leaves as a string past 2^53, where a
 * number would round). ``undefined`` unless it is an unsigned integer.
 */
export function exactSeed(value: unknown): bigint | undefined {
  if (typeof value === "bigint") return value >= 0n ? value : undefined;
  if (typeof value === "number") return Number.isSafeInteger(value) && value >= 0 ? BigInt(value) : undefined;
  if (typeof value === "string" && /^\d+$/.test(value.trim())) return BigInt(value.trim());
  return undefined;
}

export function parseApiJson(text: string): unknown {
  if (!text.includes('"seed"')) {
    return JSON.parse(text);
  }
  return JSON.parse(preserveLargeSeedIntegers(text));
}

/** ``payload`` as JSON with every bigint written as an exact integer. */
export function serializeExactJson(payload: unknown): string {
  const markers = new Map<string, string>();
  let index = 0;
  const serialized = JSON.stringify(payload, (_key, value) => {
    if (typeof value !== "bigint") {
      return value;
    }
    const marker = `__IMAGO_EXACT_INTEGER_${index++}__`;
    markers.set(marker, value.toString());
    return marker;
  });
  return [...markers].reduce(
    (body, [marker, integer]) =>
      body.replace(`"${marker}"`, integer),
    serialized,
  );
}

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

interface CachedResponse<T> {
  value: T;
  key: string;
}

// The Studio remounts on every navigation; remembering the last
// configuration lets it render immediately while a refetch revalidates.
let cachedDefaults: CachedResponse<GenerationDefaults> | null = null;
let cachedRecipes: CachedResponse<RecipesResponse> | null = null;
let cachedLoras: CachedResponse<LorasResponse> | null = null;
let cachedComparisonOptions: CachedResponse<ComparisonOptionsResponse> | null = null;

function expandModelBackends(
  rawBackends: Record<string, ModelBackend | ModelBackendRef>,
  families?: Record<string, ModelBackend>,
): Record<string, ModelBackend> {
  if (!families) {
    return rawBackends as Record<string, ModelBackend>;
  }
  const expanded: Record<string, ModelBackend> = {};
  for (const [modelId, entry] of Object.entries(rawBackends)) {
    if ("backend_id" in entry && typeof entry.backend_id === "string") {
      const family = families[entry.backend_id];
      if (family) {
        expanded[modelId] = {
          ...family,
          ...(entry.model_label !== undefined ? { model_label: entry.model_label } : {}),
          ...(entry.model_badge !== undefined ? { model_badge: entry.model_badge } : {}),
        };
        continue;
      }
    }
    expanded[modelId] = entry as ModelBackend;
  }
  return expanded;
}

export function hydrateGenerationDefaults(raw: GenerationDefaults): GenerationDefaults {
  const options = raw.options;
  const expandedBackends = expandModelBackends(
    options.model_backends as Record<string, ModelBackend | ModelBackendRef>,
    options.backend_families,
  );
  return {
    ...raw,
    options: {
      ...options,
      model_backends: expandedBackends,
      lora_collections: options.lora_collections ?? [],
    },
  };
}

function remember<T>(
  previous: CachedResponse<T> | null,
  value: T,
): CachedResponse<T> {
  const key = serializeExactJson(value);
  return previous?.key === key ? previous : { value, key };
}

// Bumped whenever a configuration mutation starts or settles, so a read that
// was in flight across a mutation is retried instead of reporting stale data.
let configurationGeneration = 0;

export function invalidateStudioConfiguration(): void {
  configurationGeneration += 1;
  cachedDefaults = null;
  cachedRecipes = null;
  cachedLoras = null;
  cachedComparisonOptions = null;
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
    cachedComparisonOptions = remember(cachedComparisonOptions, response);
    return cachedComparisonOptions.value;
  },

  cachedComparisonOptions(): ComparisonOptionsResponse | null {
    return cachedComparisonOptions?.value ?? null;
  },

  async currentComparisonOptions(
    signal?: AbortSignal,
  ): Promise<ComparisonOptionsResponse> {
    return api.cachedComparisonOptions() ?? api.comparisonOptions(signal);
  },

  comparison(
    id: string,
    signal?: AbortSignal,
  ): Promise<ComparisonRunResponse> {
    return requestJson(`/v1/comparisons/${encodeURIComponent(id)}`, {
      signal,
    });
  },

  renameComparison(
    id: string,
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
    id: string,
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
    id: string,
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
    id: string,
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
    const raw = await readStudioConfiguration<GenerationDefaults>("/v1/defaults", signal);
    const response = hydrateGenerationDefaults(raw);
    for (const backend of Object.values(response.options.model_backends)) {
      registerServiceTranslations(backend.translations);
    }
    cachedDefaults = remember(cachedDefaults, response);
    return cachedDefaults.value;
  },

  cachedDefaults(): GenerationDefaults | null {
    return cachedDefaults?.value ?? null;
  },

  /** The defaults already loaded, or loaded now. */
  async currentDefaults(signal?: AbortSignal): Promise<GenerationDefaults> {
    return api.cachedDefaults() ?? api.defaults(signal);
  },

  async loras(signal?: AbortSignal): Promise<LorasResponse> {
    const response = await readStudioConfiguration<LorasResponse>("/v1/loras", signal);
    cachedLoras = remember(cachedLoras, response);
    return cachedLoras.value;
  },

  cachedLoras(): LorasResponse | null {
    return cachedLoras?.value ?? null;
  },

  async currentLoras(signal?: AbortSignal): Promise<LorasResponse> {
    return api.cachedLoras() ?? api.loras(signal);
  },

  setDefaultRecipe(
    recipeId: string,
    signal?: AbortSignal,
  ): Promise<AppliedGenerationDefaults> {
    return mutateStudioConfiguration(() => requestJson("/v1/defaults", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: serializeExactJson({ recipe_id: recipeId }),
      signal,
    }));
  },

  async recipes(signal?: AbortSignal): Promise<RecipesResponse> {
    const response = await readStudioConfiguration<RecipesResponse>("/v1/recipes", signal);
    cachedRecipes = remember(cachedRecipes, response);
    return cachedRecipes.value;
  },

  cachedRecipes(): RecipesResponse | null {
    return cachedRecipes?.value ?? null;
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
    id: string,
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

  async deleteRecipe(id: string, signal?: AbortSignal): Promise<void> {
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

  job(id: string, signal?: AbortSignal): Promise<JobResponse> {
    return requestJson(`/v1/jobs/${encodeURIComponent(id)}`, { signal });
  },

  promoteJob(
    id: string,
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

  async cancelJob(id: string, signal?: AbortSignal): Promise<void> {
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
    imageId: string,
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
    id: string,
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

  async deleteImage(id: string, signal?: AbortSignal): Promise<void> {
    await requestJson<undefined>(
      `/v1/images/${encodeURIComponent(id)}`,
      {
        method: "DELETE",
        signal,
      },
    );
  },

  deleteImages(
    ids: string[],
    signal?: AbortSignal,
  ): Promise<BulkDeleteResponse> {
    return requestJson("/v1/images/delete", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ids }),
      signal,
    });
  },

  async archiveImages(ids: string[], signal?: AbortSignal): Promise<Blob> {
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
    id: string,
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
    id: string,
    signal?: AbortSignal,
  ): Promise<void> {
    await requestJson<undefined>(
      `/v1/workflow-templates/${encodeURIComponent(id)}`,
      { method: "DELETE", signal },
    );
  },

  saveWorkflowTemplatePreview(
    id: string,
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

  deleteWorkflowTemplatePreview(
    id: string,
    signal?: AbortSignal,
  ): Promise<WorkflowTemplateResponse> {
    return requestJson(
      `/v1/workflow-templates/${encodeURIComponent(id)}/preview`,
      { method: "DELETE", signal },
    );
  },

  workflowRuns(
    limit = 30,
    signal?: AbortSignal,
  ): Promise<WorkflowRunsResponse> {
    return requestJson(`/v1/workflow-runs?limit=${limit}`, { signal });
  },

  workflowRun(
    id: string,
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
    runId: string,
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
    runId: string,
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
    runId: string,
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
    runId: string,
    signal?: AbortSignal,
  ): Promise<void> {
    await requestJson<undefined>(
      `/v1/workflow-runs/${encodeURIComponent(runId)}`,
      { method: "DELETE", signal },
    );
  },

  promoteWorkflowRun(
    runId: string,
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
    runId: string,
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
    id: string,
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
    sessionId: string,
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
    sessionId: string,
    turnId: string,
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
    sessionId: string,
    turnId: string,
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
    sessionId: string,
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
    sessionId: string,
    signal?: AbortSignal,
  ): Promise<void> {
    await requestJson<undefined>(
      `/v1/edit-sessions/${encodeURIComponent(sessionId)}`,
      { method: "DELETE", signal },
    );
  },

  deleteEditTurn(
    sessionId: string,
    turnId: string,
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

/** True for the rejection of a request whose AbortSignal fired. */
export function isAbortError(error: unknown): boolean {
  return error instanceof DOMException && error.name === "AbortError";
}
