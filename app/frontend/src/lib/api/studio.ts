import type {
  AppliedGenerationDefaults,
  GenerationDefaults,
  LorasResponse,
  RecipeDraft,
  RecipeId,
  RecipeResponse,
  RecipesResponse,
  ServiceStatus,
} from "../../types/api";
import {
  decodeGenerationDefaults,
  serializeExactJson,
  type GenerationDefaultsWire,
} from "../decoders";
import { queryKeys } from "../queryKeys";
import {
  mutateRecipeConfiguration,
  readFromQueryCache,
  readLoraConfiguration,
  readRecipeConfiguration,
  requestJson,
  storeInQueryCache,
  writeDefaultsSnapshot,
} from "./client";

export const studioApi = {
  status(signal?: AbortSignal): Promise<ServiceStatus> {
    return requestJson("/v1/status", { signal });
  },

  /** Unchanged responses keep the previously returned object identity. */
  async defaults(signal?: AbortSignal): Promise<GenerationDefaults> {
    const raw = await readRecipeConfiguration<GenerationDefaultsWire>(
      "/v1/defaults",
      signal,
    );
    writeDefaultsSnapshot(raw);
    const hydrated = decodeGenerationDefaults(raw);
    return storeInQueryCache(queryKeys.defaults(), hydrated);
  },

  cachedDefaults(): GenerationDefaults | null {
    return readFromQueryCache<GenerationDefaults>(queryKeys.defaults());
  },

  /** The defaults already loaded, or loaded now. */
  async currentDefaults(signal?: AbortSignal): Promise<GenerationDefaults> {
    return this.cachedDefaults() ?? this.defaults(signal);
  },

  async loras(signal?: AbortSignal): Promise<LorasResponse> {
    const response = await readLoraConfiguration<LorasResponse>(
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
    const raw = await mutateRecipeConfiguration(() =>
      requestJson<GenerationDefaultsWire>("/v1/defaults", {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: serializeExactJson({ recipe_id: recipeId }),
        signal,
      }),
    );
    writeDefaultsSnapshot(raw);
    const hydrated = decodeGenerationDefaults(raw);
    return storeInQueryCache(queryKeys.defaults(), hydrated);
  },

  async recipes(signal?: AbortSignal): Promise<RecipesResponse> {
    const response = await readRecipeConfiguration<RecipesResponse>(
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
    return mutateRecipeConfiguration(() =>
      requestJson("/v1/recipes", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: serializeExactJson(recipe),
        signal,
      }),
    );
  },

  updateRecipe(
    id: RecipeId,
    recipe: RecipeDraft,
    signal?: AbortSignal,
  ): Promise<RecipeResponse> {
    return mutateRecipeConfiguration(() =>
      requestJson(`/v1/recipes/${encodeURIComponent(id)}`, {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: serializeExactJson(recipe),
        signal,
      }),
    );
  },

  async deleteRecipe(id: RecipeId, signal?: AbortSignal): Promise<void> {
    await mutateRecipeConfiguration(() =>
      requestJson<undefined>(`/v1/recipes/${encodeURIComponent(id)}`, {
        method: "DELETE",
        signal,
      }),
    );
  },
};
