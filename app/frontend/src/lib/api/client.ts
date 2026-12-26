import type { GenerationDefaults } from "../../types/api";
import { ApiError, parseApiError } from "../apiErrors";
import {
  decodeGenerationDefaults,
  parseApiJson,
  serializeExactJson,
  type GenerationDefaultsWire,
} from "../decoders";
import { getActiveQueryClient, isTestingQueryClient } from "../queryClient";
import { queryKeys } from "../queryKeys";
import { readStored, writeStored } from "../storage";
import { STORAGE_KEYS } from "../storageKeys";

/** The error a failed response reports, from its JSON body when it has one. */
export async function responseError(response: Response): Promise<ApiError> {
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

export async function requestJson<T>(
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
export function storeInQueryCache<T>(queryKey: readonly unknown[], nextValue: T): T {
  const client = getActiveQueryClient();
  return client.setQueryData<T>(queryKey, nextValue) ?? nextValue;
}

export function readFromQueryCache<T>(queryKey: readonly unknown[]): T | null {
  return getActiveQueryClient().getQueryData<T>(queryKey) ?? null;
}

export function paginatedPath(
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

// Separate generation counters let recipe edits retry in-flight defaults/recipe
// reads without discarding or re-fetching the static 200 KB LoRA catalog.
let recipeConfigGeneration = 0;
let loraConfigGeneration = 0;

const DEFAULTS_SNAPSHOT_VERSION = 1;

interface DefaultsSnapshotEnvelope {
  version: number;
  wire: GenerationDefaultsWire;
}

export function clearDefaultsSnapshot(): void {
  writeStored(STORAGE_KEYS.defaultsCache, null, "session");
}

export function writeDefaultsSnapshot(wire: GenerationDefaultsWire): void {
  if (isTestingQueryClient()) {
    return;
  }
  try {
    const envelope: DefaultsSnapshotEnvelope = {
      version: DEFAULTS_SNAPSHOT_VERSION,
      wire,
    };
    writeStored(
      STORAGE_KEYS.defaultsCache,
      serializeExactJson(envelope),
      "session",
    );
  } catch {
    /* Private browsing / quota limits degrade cleanly to in-memory cache. */
  }
}

/**
 * Hydrates the warm `/v1/defaults` wire snapshot from `sessionStorage` so a
 * browser reload renders Studio immediately while TanStack Query revalidates
 * in the background.
 */
export function readDefaultsSnapshot(): GenerationDefaults | undefined {
  if (isTestingQueryClient()) {
    return undefined;
  }
  const raw = readStored(STORAGE_KEYS.defaultsCache, "session");
  if (!raw) {
    return undefined;
  }
  try {
    const parsed = parseApiJson(raw) as Partial<DefaultsSnapshotEnvelope> | null;
    if (
      !parsed ||
      parsed.version !== DEFAULTS_SNAPSHOT_VERSION ||
      !parsed.wire ||
      typeof parsed.wire !== "object"
    ) {
      clearDefaultsSnapshot();
      return undefined;
    }
    return decodeGenerationDefaults(parsed.wire);
  } catch {
    clearDefaultsSnapshot();
    return undefined;
  }
}

/** Invalidates recipe-scoped configuration while keeping the LoRA catalog warm. */
export function invalidateRecipeConfiguration(): void {
  recipeConfigGeneration += 1;
  clearDefaultsSnapshot();
  const client = getActiveQueryClient();
  client.removeQueries({ queryKey: queryKeys.defaults(), exact: true });
  client.removeQueries({ queryKey: queryKeys.recipes(), exact: true });
  client.removeQueries({ queryKey: queryKeys.comparisons.options(), exact: true });
}

/** Invalidates every cached Studio configuration catalog (defaults, recipes, LoRAs, comparison options). */
export function invalidateStudioConfiguration(): void {
  recipeConfigGeneration += 1;
  loraConfigGeneration += 1;
  clearDefaultsSnapshot();
  const client = getActiveQueryClient();
  client.removeQueries({ queryKey: queryKeys.defaults(), exact: true });
  client.removeQueries({ queryKey: queryKeys.recipes(), exact: true });
  client.removeQueries({ queryKey: queryKeys.loras(), exact: true });
  client.removeQueries({ queryKey: queryKeys.comparisons.options(), exact: true });
}

export function mutateRecipeConfiguration<T>(request: () => Promise<T>): Promise<T> {
  invalidateRecipeConfiguration();
  return request().finally(invalidateRecipeConfiguration);
}

export async function readRecipeConfiguration<T>(
  path: string,
  signal?: AbortSignal,
): Promise<T> {
  for (let attempt = 1; ; attempt += 1) {
    const generation = recipeConfigGeneration;
    const response = await requestJson<T>(path, { signal });
    if (generation === recipeConfigGeneration || attempt >= 3) return response;
  }
}

export async function readLoraConfiguration<T>(
  path: string,
  signal?: AbortSignal,
): Promise<T> {
  for (let attempt = 1; ; attempt += 1) {
    const generation = loraConfigGeneration;
    const response = await requestJson<T>(path, { signal });
    if (generation === loraConfigGeneration || attempt >= 3) return response;
  }
}
